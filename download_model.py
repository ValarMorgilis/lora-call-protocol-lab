#!/usr/bin/env python3
"""
Скрипт для загрузки файлов модели с Hugging Face.

Особенности:
- Перед загрузкой сравнивает хэш файла на сервере (ETag) с хэшем файла на диске.
  Если хэш совпадает - файл не скачивается. Если отличается - скачивается заново.
- Позволяет скачать несколько ссылок в одну указанную папку.
- Поддерживает запуск из командной строки:
    python download_model.py -d "d:\\LLM\\models\\folder" URL1 URL2 ...
"""

import argparse
import hashlib
import os
import re
import sys
from typing import Optional, Tuple
from urllib.parse import urlparse, unquote

import requests
from tqdm import tqdm

CHUNK_SIZE = 1024 * 1024  # 1 MB

# Папка назначения по умолчанию (используется, если не передана через -d)
DEFAULT_DESTINATION_FOLDER = r"d:\LLM\LLM_models\Qwen2.5-7B-Instruct"

# Источник: https://huggingface.co/Qwen/Qwen2.5-7B-Instruct
# (safetensors BF16, ~15.2 GB; список файлов сверен с HF API 2026-12-11)
BASE_URL = "https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/resolve/main"

# Ссылки по умолчанию (используются, если не переданы через командную строку)
DEFAULT_URLS = [
    # Веса модели (4 шарда, ~15.2 GB суммарно)
    f"{BASE_URL}/model-00001-of-00004.safetensors",
    f"{BASE_URL}/model-00002-of-00004.safetensors",
    f"{BASE_URL}/model-00003-of-00004.safetensors",
    f"{BASE_URL}/model-00004-of-00004.safetensors",
    # Индекс шардов и конфиги
    f"{BASE_URL}/model.safetensors.index.json",
    f"{BASE_URL}/config.json",
    f"{BASE_URL}/generation_config.json",
    # Токенизатор
    f"{BASE_URL}/tokenizer.json",
    f"{BASE_URL}/tokenizer_config.json",
    f"{BASE_URL}/vocab.json",
    f"{BASE_URL}/merges.txt",
    # Лицензия Apache-2.0 (пригодится для README репозитория)
    f"{BASE_URL}/LICENSE",
]


def extract_filename_from_url(url: str) -> str:
    """
    Извлекает имя файла из URL.

    Args:
        url: URL файла

    Returns:
        Имя файла из последнего сегмента пути URL
    """
    parsed = urlparse(url)
    filename = os.path.basename(unquote(parsed.path))

    # Если имя файла пустое, используем имя по умолчанию
    if not filename:
        filename = "downloaded_file"

    return filename


def normalize_etag(etag: Optional[str]) -> Optional[str]:
    """Приводит ETag к «чистому» виду (без кавычек, W/ и префикса sha256:)."""
    if not etag:
        return None

    value = etag.strip()
    if value.startswith("W/"):
        value = value[2:]
    value = value.strip('"').strip()

    # Hugging Face иногда отдаёт etag в виде "sha256:<hash>"
    if value.lower().startswith("sha256:"):
        value = value.split(":", 1)[1]

    return value or None


def detect_hash_algorithm(etag: Optional[str]) -> Optional[str]:
    """
    Определяет алгоритм хэширования по длине hex-строки ETag.

    Returns:
        'md5' | 'sha1' | 'sha256' или None, если ETag не является хэшем
        (например, составной ETag вида "abc-123").
    """
    if not etag or not re.fullmatch(r"[0-9a-fA-F]+", etag):
        return None

    return {
        32: "md5",
        40: "sha1",
        64: "sha256",
    }.get(len(etag))


def _parse_size(value: Optional[str]) -> Optional[int]:
    """Парсит размер из заголовка, возвращает None при неудаче."""
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def get_remote_file_info(url: str) -> Tuple[Optional[str], Optional[int]]:
    """
    Получает информацию о файле на сервере.

    Returns:
        Кортеж (etag, размер_в_байтах). Любое значение может быть None.
    """
    etag: Optional[str] = None
    size: Optional[int] = None

    # 1) HEAD без редиректов: Hugging Face отдаёт x-linked-etag/x-linked-size
    try:
        response = requests.head(url, allow_redirects=False, timeout=60)
        response.raise_for_status()
        etag = normalize_etag(
            response.headers.get("x-linked-etag") or response.headers.get("etag")
        )
        size = _parse_size(
            response.headers.get("x-linked-size") or response.headers.get("content-length")
        )
    except requests.exceptions.RequestException as e:
        print(f"  Предупреждение: HEAD-запрос не удался: {e}")

    # 2) Если чего-то не хватает - идём по редиректам (CDN)
    if etag is None or size is None:
        try:
            response = requests.head(url, allow_redirects=True, timeout=60)
            response.raise_for_status()
            if etag is None:
                etag = normalize_etag(
                    response.headers.get("x-linked-etag") or response.headers.get("etag")
                )
            if size is None:
                size = _parse_size(
                    response.headers.get("x-linked-size")
                    or response.headers.get("content-length")
                )
        except requests.exceptions.RequestException as e:
            print(f"  Предупреждение: не удалось получить заголовки файла: {e}")

    return etag, size


def calculate_file_hash(
    file_path: str,
    algorithm: str,
    description: Optional[str] = None,
) -> str:
    """Считает хэш файла на диске (потоково, с прогресс-баром).

    Для sha1 учитывается, что ETag не-LFS файлов на Hugging Face — это
    git-blob OID, т.е. sha1 от конкатенации b"blob <size>\\0" и содержимого,
    а не чистый sha1 байтов файла. LFS-файлы отдаются с x-linked-etag =
    sha256 содержимого, для них префикс не добавляется.
    """
    total_size = os.path.getsize(file_path)
    hasher = hashlib.new(algorithm)
    if algorithm == "sha1":
        hasher.update(f"blob {total_size}\0".encode("utf-8"))

    with open(file_path, "rb") as file, tqdm(
        desc=description or f"Хэширование {os.path.basename(file_path)}",
        total=total_size,
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
        leave=False,
    ) as progress_bar:
        for chunk in iter(lambda: file.read(CHUNK_SIZE), b""):
            hasher.update(chunk)
            progress_bar.update(len(chunk))

    return hasher.hexdigest()


def is_local_file_up_to_date(
    destination_path: str,
    remote_etag: Optional[str],
    remote_size: Optional[int],
) -> bool:
    """
    Проверяет, совпадает ли локальный файл с файлом на сервере.

    Сначала сравнивается размер, затем (если удалось определить алгоритм) хэш.
    """
    if not os.path.exists(destination_path):
        print("  Локального файла нет.")
        return False

    local_size = os.path.getsize(destination_path)

    if remote_size is not None and local_size != remote_size:
        print(
            f"  Размер отличается: локально {local_size / (1024 ** 3):.2f} GB, "
            f"на сервере {remote_size / (1024 ** 3):.2f} GB."
        )
        return False

    algorithm = detect_hash_algorithm(remote_etag)
    if algorithm is None:
        # Хэш с сервера недоступен - ориентируемся только на размер
        if remote_size is not None and local_size == remote_size:
            print("  Хэш сервера недоступен, но размер совпадает - считаем файл актуальным.")
            return True
        print("  Не удалось проверить файл (нет данных о хэше и размере).")
        return False

    print(f"  Считаем локальный {algorithm} файла для сравнения с сервером...")
    local_hash = calculate_file_hash(
        destination_path,
        algorithm,
        description=f"Проверка {os.path.basename(destination_path)}",
    )

    if local_hash.lower() == remote_etag.lower():
        print("  ✅ Хэш совпадает с сервером - файл актуален.")
        return True

    print("  ❌ Хэш отличается от серверного - файл будет скачан заново.")
    return False


def download_file(url: str, destination_path: str) -> bool:
    """
    Загружает файл по URL с отображением прогресса.

    Перед загрузкой сверяет хэш/размер файла на сервере с локальным файлом.
    Загрузка выполняется во временный файл, который затем атомарно
    переименовывается в целевой.

    Args:
        url: URL файла для загрузки
        destination_path: Полный путь для сохранения файла

    Returns:
        True если файл загружен (или уже актуален), False в противном случае
    """
    filename = os.path.basename(destination_path)

    try:
        print("Получение информации о файле на сервере...")
        remote_etag, remote_size = get_remote_file_info(url)

        if remote_etag:
            print(f"  ETag сервера: {remote_etag}")
        if remote_size is not None:
            print(f"  Размер на сервере: {remote_size / (1024 ** 3):.2f} GB")

        # Проверяем, актуален ли уже скачанный файл
        if is_local_file_up_to_date(destination_path, remote_etag, remote_size):
            print(f"Файл уже актуален: {destination_path}")
            return True

        # Создаём папку, если она не существует
        destination_dir = os.path.dirname(destination_path)
        if destination_dir:
            os.makedirs(destination_dir, exist_ok=True)

        temp_path = destination_path + ".part"

        print(f"Загрузка файла: {filename}")
        if remote_size is not None:
            print(f"Размер файла: {remote_size / (1024 ** 3):.2f} GB")

        # Отправляем GET-запрос с потоковой загрузкой
        with requests.get(url, stream=True, timeout=60) as response:
            response.raise_for_status()

            total_size = remote_size
            if total_size is None:
                total_size = _parse_size(response.headers.get("content-length"))

            with open(temp_path, "wb") as file, tqdm(
                desc=filename,
                total=total_size,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
            ) as progress_bar:
                for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
                    if chunk:
                        file.write(chunk)
                        progress_bar.update(len(chunk))

        # Проверяем хэш скачанного файла (если сервер его отдал)
        algorithm = detect_hash_algorithm(remote_etag)
        if algorithm is not None:
            print("Проверка целостности скачанного файла...")
            downloaded_hash = calculate_file_hash(
                temp_path,
                algorithm,
                description=f"Проверка {filename}",
            )
            if downloaded_hash.lower() != remote_etag.lower():
                os.remove(temp_path)
                print("Ошибка: хэш скачанного файла не совпадает с серверным. Файл удалён.")
                return False

        # Атомарно заменяем целевой файл
        os.replace(temp_path, destination_path)

        print(f"Файл успешно загружен: {destination_path}")
        return True

    except requests.exceptions.RequestException as e:
        print(f"Ошибка при загрузке файла: {e}")
        return False
    except Exception as e:
        print(f"Неожиданная ошибка: {e}")
        return False


def download_many(urls, destination_folder: str) -> bool:
    """Скачивает несколько ссылок в одну папку. Возвращает True, если всё успешно."""
    os.makedirs(destination_folder, exist_ok=True)

    failed_urls = []
    total = len(urls)

    for index, url in enumerate(urls, start=1):
        filename = extract_filename_from_url(url)
        destination_path = os.path.join(destination_folder, filename)

        print("=" * 60)
        print(f"Файл {index} из {total}: {filename}")
        print("=" * 60)
        print(f"URL: {url}")
        print(f"Папка назначения: {destination_folder}")
        print(f"Полный путь: {destination_path}")
        print("-" * 60)

        success = download_file(url, destination_path)

        if success and os.path.exists(destination_path):
            file_size = os.path.getsize(destination_path)
            print(f"✅ Готово. Размер файла: {file_size / (1024 ** 3):.2f} GB")
        else:
            print("❌ Загрузка не удалась!")
            failed_urls.append(url)

        print()

    print("=" * 60)
    if failed_urls:
        print(f"Не удалось скачать {len(failed_urls)} из {total} файлов:")
        for url in failed_urls:
            print(f"  - {url}")
        return False

    print(f"Все файлы ({total}) успешно загружены.")
    return True


def parse_args(argv=None):
    """Разбор аргументов командной строки."""
    parser = argparse.ArgumentParser(
        description="Скачивание файлов модели с проверкой хэша (ETag) на сервере.",
    )
    parser.add_argument(
        "urls",
        nargs="*",
        help="Ссылки на файлы. Если не указаны, используются ссылки из DEFAULT_URLS.",
    )
    parser.add_argument(
        "-d",
        "--dest",
        default=DEFAULT_DESTINATION_FOLDER,
        help=f"Папка назначения (по умолчанию: {DEFAULT_DESTINATION_FOLDER})",
    )
    return parser.parse_args(argv)


def main():
    """Основная функция скрипта"""
    args = parse_args()

    urls = args.urls if args.urls else DEFAULT_URLS
    destination_folder = args.dest

    print("=" * 60)
    print("Скрипт загрузки модели")
    print("=" * 60)
    print(f"Ссылок к загрузке: {len(urls)}")
    print(f"Папка назначения: {destination_folder}")
    print("=" * 60)
    print()

    success = download_many(urls, destination_folder)

    if not success:
        sys.exit(1)


if __name__ == "__main__":
    main()

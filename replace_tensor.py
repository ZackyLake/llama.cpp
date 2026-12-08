#!/usr/bin/env python3
from __future__ import annotations

import argparse
import mmap
import re
import sys
from pathlib import Path
from typing import BinaryIO

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent / "gguf-py"))
import gguf


MAX_MAP_BYTES = 4 * 1024**3


def open_gguf(path: Path) -> gguf.GGUFReader:
    reader = gguf.GGUFReader(path)
    split_count = reader.get_field(gguf.Keys.Split.LLM_KV_SPLIT_COUNT)
    if split_count is not None and split_count.contents() != 1:
        raise ValueError(f"{path}: expected a single GGUF file, not a model shard")
    return reader


def copy_tensor_data(
    tensor: gguf.ReaderTensor,
    source: BinaryIO,
    output: BinaryIO,
    progress: tqdm,
    max_map_bytes: int,
) -> None:
    granularity = mmap.ALLOCATIONGRANULARITY
    offset = tensor.data_offset
    remaining = tensor.n_bytes
    while remaining:
        prefix = offset % granularity
        chunk_size = min(remaining, max_map_bytes - prefix)
        with mmap.mmap(
            source.fileno(), prefix + chunk_size, access=mmap.ACCESS_READ, offset=offset - prefix,
        ) as mapped:
            with memoryview(mapped) as view, view[prefix:prefix + chunk_size] as chunk:
                written = 0
                while written < chunk_size:
                    with chunk[written:] as part:
                        count = output.write(part)
                    if count is None or count <= 0:
                        raise OSError(f"short write while copying tensor {tensor.name}")
                    written += count
                    progress.update(count)
        offset += chunk_size
        remaining -= chunk_size


def print_replacements(tensors: list[gguf.ReaderTensor]) -> None:
    print("Tensors to replace:")
    print("\n".join(f"  {tensor.name}" for tensor in tensors) or "  (none)", flush=True)


def replace_tensors(
    src_path: Path,
    upd_path: Path,
    pattern: str | None = None,
    max_map_bytes: int = MAX_MAP_BYTES,
    *,
    out_dir: Path | None = None,
    inplace: bool = False,
) -> Path | None:
    if max_map_bytes <= mmap.ALLOCATIONGRANULARITY:
        raise ValueError("mmap window must be larger than the allocation granularity")
    regex = re.compile(pattern) if pattern is not None else None
    output_path = src_path
    if not inplace:
        output_path = src_path.with_name(f"{src_path.stem}-replaced.gguf")
        if out_dir is not None:
            if not out_dir.is_dir():
                raise NotADirectoryError(f"output directory does not exist or is not a directory: {out_dir}")
            output_path = out_dir / output_path.name
        if output_path.exists() or output_path.is_symlink():
            raise FileExistsError(f"output already exists: {output_path}")

    src = open_gguf(src_path)
    upd = open_gguf(upd_path)
    upd_tensors = {tensor.name: tensor for tensor in upd.tensors}
    replacements = [
        tensor for tensor in src.tensors
        if tensor.name in upd_tensors and (regex is None or regex.search(tensor.name))
    ]
    if replacements and src.endianess != upd.endianess:
        raise ValueError("src and upd must have the same endianness to copy replacement tensors")

    if inplace:
        for tensor in replacements:
            replacement = upd_tensors[tensor.name]
            src_shape = tensor.shape.tolist()
            upd_shape = replacement.shape.tolist()
            if (tensor.tensor_type, src_shape, tensor.n_bytes) != (replacement.tensor_type, upd_shape, replacement.n_bytes):
                raise ValueError(
                    f"{tensor.name}: in-place replacement requires matching type, shape and byte size; "
                    f"src: {tensor.tensor_type.name} {src_shape} ({tensor.n_bytes} bytes), "
                    f"upd: {replacement.tensor_type.name} {upd_shape} ({replacement.n_bytes} bytes)",
                )

        print_replacements(replacements)
        if not replacements:
            return src_path
        try:
            confirmation = input(f"This will overwrite tensor data in {src_path}. Type 'yes' to continue: ")
        except (EOFError, KeyboardInterrupt):
            return None
        if confirmation.strip() != "yes":
            return None

        total_bytes = sum(tensor.n_bytes for tensor in replacements)
        with upd_path.open("rb") as source, src_path.open("r+b") as output:
            with tqdm(total=total_bytes, desc="Replacing tensors", unit="B", unit_scale=True) as progress:
                for tensor in replacements:
                    output.seek(tensor.data_offset)
                    copy_tensor_data(upd_tensors[tensor.name], source, output, progress, max_map_bytes)
        return src_path

    arch_key = gguf.Keys.General.ARCHITECTURE
    alignment_key = gguf.Keys.General.ALIGNMENT
    arch = src.get_field(arch_key)
    if arch is None or arch.types != [gguf.GGUFValueType.STRING]:
        raise ValueError(f"{src_path}: missing or invalid {arch_key}")
    writer = gguf.GGUFWriter(output_path, arch.contents(), endianess=src.endianess)
    if src.get_field(alignment_key) is not None:
        writer.add_custom_alignment(src.alignment)
    for field in src.fields.values():
        if not field.types or field.name in (arch_key, alignment_key) or field.name.startswith(("GGUF.", "split.")):
            continue
        value_type = field.types[0]
        sub_type = field.types[-1] if value_type == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), value_type, sub_type=sub_type)

    replacement_names = {tensor.name for tensor in replacements}
    tensors = [upd_tensors[tensor.name] if tensor.name in replacement_names else tensor for tensor in src.tensors]
    for tensor in tensors:
        writer.add_tensor_info(
            tensor.name, tensor.data.shape, tensor.data.dtype, tensor.n_bytes, raw_dtype=tensor.tensor_type,
        )

    print_replacements(replacements)
    with src_path.open("rb") as src_file, upd_path.open("rb") as upd_file:
        try:
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_ti_data_to_file()
            assert writer.fout is not None
            output = writer.fout[0]
            writer.write_padding(output, output.tell())

            with tqdm(total=sum(tensor.n_bytes for tensor in tensors), desc="Writing GGUF", unit="B", unit_scale=True) as progress:
                for tensor in tensors:
                    source = upd_file if tensor.name in replacement_names else src_file
                    copy_tensor_data(tensor, source, output, progress, max_map_bytes)
                    writer.write_padding(output, tensor.n_bytes)
            writer.flush()
        finally:
            writer.close()

    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Replace matching tensors in src with tensors from upd")
    parser.add_argument("src", type=Path, help="source GGUF file")
    parser.add_argument("upd", type=Path, help="GGUF file containing replacement tensors")
    parser.add_argument("pattern", nargs="?", help="optional regex to search tensor names")
    parser.add_argument("--out_dir", type=Path, help="existing output directory (default: source directory)")
    parser.add_argument("--inplace", action="store_true", help="overwrite matching tensor data in src after confirmation (ignores --out_dir)")
    args = parser.parse_args(argv)

    try:
        output_path = replace_tensors(args.src, args.upd, args.pattern, out_dir=args.out_dir, inplace=args.inplace)
    except (OSError, ValueError, RuntimeError, KeyError, re.error) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if output_path is None:
        print("Cancelled; source file was not modified.")
        return 1

    print(f"Output: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
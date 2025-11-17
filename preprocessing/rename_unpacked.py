import argparse
import logging
import re
from pathlib import Path

MD5_RE = re.compile(r'^[0-9a-f]{32}$')


def rename_unpacked(root_dir: Path):
    """
    Rename files from unpacked_<md5> to <md5> in x86 and x64 subdirectories.
    
    Args:
        root_dir: Root directory containing x86/ and x64/ subdirectories
    """
    root_path = Path(root_dir)
    renamed_count = 0
    
    for arch in ("x86", "x64"):
        arch_dir = root_path / arch
        if not arch_dir.is_dir():
            logging.warning(f"{arch_dir} does not exist or is not a directory, skipping.")
            continue

        for fname in arch_dir.iterdir():
            if not fname.is_file() or not fname.name.startswith("unpacked_"):
                continue

            md5_only = fname.name[len("unpacked_"):]
            if not MD5_RE.match(md5_only):
                logging.warning(f"File with prefix unpacked_ but '{md5_only}' is not a valid MD5, skipping.")
                continue

            new_path = arch_dir / md5_only

            if new_path.exists():
                # if it already exists, overwrite the old file instead of skipping
                logging.warning(f"{new_path} already exists, replacing.")
                new_path.unlink()
            
            fname.rename(new_path)
            renamed_count += 1
            logging.info(f"Renamed:\n  {fname} -> {new_path}")
    
    logging.info(f"Renaming complete. Renamed {renamed_count} files.")


def main():
    parser = argparse.ArgumentParser(
        description="Rename unpacked_<md5> -> <md5> in x86 and x64 subfolders"
    )
    parser.add_argument(
        "root_dir",
        nargs="?",
        type=str,
        help="Folder that contains subfolders x86/ and x64/"
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    
    if args.root_dir:
        root_dir = Path(args.root_dir)
    else:
        from config import get_config
        cfg = get_config()
        samples_dir = cfg.get_path("paths.samples_dir", Path("samples"))
        unpacked_subdir = cfg.get("paths.samples_subdirs.unpacked", "unpacked-flexo-samples-44")
        root_dir = samples_dir / unpacked_subdir
    
    rename_unpacked(root_dir)


if __name__ == "__main__":
    main()

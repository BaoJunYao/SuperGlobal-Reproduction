"""Prepare the official R50 checkpoint and the Revisited Oxford image set."""
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT / "inputs"
DATA = ROOT / "data" / "roxford5k"
PHOTOS = DATA / "jpg"
WEIGHTS = INPUTS / "CVPR2022_CVNet_R50.pyth"
LABELS = INPUTS / "gnd_roxford5k.pkl"
ARCHIVE = INPUTS / "oxford5k.zip"
WEIGHT_BYTES = 141090373
LABEL_URL = "https://cmp.felk.cvut.cz/revisitop/data/datasets/roxford5k/gnd_roxford5k.pkl"
IMAGES_URL = "https://api.kaggle.com/v1/datasets/download/vadimshabashov/oxford5k"
DRIVE_ID = "1TNMrFY65ZMre9bWoUvLLKnIYv34h0pLB"


def fetch(path, command, validate):
    if path.is_file():
        validate(path)
        return
    partial = path.with_suffix(path.suffix + ".part")
    print(f"正在下载 {path.name}", flush=True)
    try:
        subprocess.run([*command, str(partial)], check=True)
        validate(partial)
        partial.replace(path)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise SystemExit(f"{path.name} 下载失败。也可以手动上传到 {path}，再运行 prepare。\n{exc}") from exc


def check_weight(path):
    if path.stat().st_size != WEIGHT_BYTES:
        raise ValueError(f"R50 权重应为 {WEIGHT_BYTES} 字节，请检查文件 {path}")


def read_labels(path):
    try:
        with path.open("rb") as stream:
            meta = pickle.load(stream, encoding="latin1")
        if len(meta["qimlist"]) != 70 or len(meta["imlist"]) != 4993 or len(meta["gnd"]) != 70:
            raise ValueError("评测需要 70 个查询和 4993 张图库图片")
        names = {str(stem) + ".jpg" for stem in [*meta["imlist"], *meta["qimlist"]]}
        if any(Path(name).name != name for name in names):
            raise ValueError("标注中出现了无效的文件名")
        return names
    except Exception as exc:
        raise ValueError(f"无法读取 ROxford5k 官方标注 {path}：{exc}") from exc


def check_archive(path):
    if not zipfile.is_zipfile(path):
        raise ValueError(f"图片包不是有效的 ZIP 文件：{path}")


def extract_images(archive, directory, names):
    with zipfile.ZipFile(archive) as images:
        files = {Path(item.filename).name: item for item in images.infolist()
                 if not item.is_dir() and Path(item.filename).name in names}
        missing = names.difference(files)
        if missing:
            raise ValueError(f"图片压缩包缺少 {len(missing)} 个标注引用的文件，例如 {min(missing)}")
        for name in sorted(names):
            path = directory / name
            entry = files[name]
            if path.is_file() and path.stat().st_size == entry.file_size:
                continue
            partial = path.with_suffix(".part")
            with images.open(entry) as source, partial.open("wb") as target:
                shutil.copyfileobj(source, target)
            partial.replace(path)


def main():
    INPUTS.mkdir(exist_ok=True)
    PHOTOS.mkdir(parents=True, exist_ok=True)
    curl = ["curl", "--fail", "--location", "--retry", "2", "--connect-timeout", "15"]
    fetch(LABELS, [*curl, LABEL_URL, "--output"], read_labels)
    gdown = Path(sys.executable).with_name("gdown")
    fetch(WEIGHTS, [str(gdown), DRIVE_ID, "-O"], check_weight)
    fetch(ARCHIVE, [*curl, IMAGES_URL, "--output"], check_archive)
    names = read_labels(LABELS)
    extract_images(ARCHIVE, PHOTOS, names)
    shutil.copyfile(LABELS, DATA / LABELS.name)
    print(f"准备完成。已核对 {len(names)} 个查询和图库引用的图片文件。")


if __name__ == "__main__":
    main()

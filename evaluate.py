"""Evaluate RN50-SuperGlobal with the original feature, ranking and mAP routines."""
import argparse
import csv
import os
from pathlib import Path
import sys
import time

from prepare import DATA, WEIGHTS, check_weight, read_labels

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "upstream"))

import torch
import torchvision
from core.checkpoint import load_checkpoint
from model.CVNet_Rerank_model import CVNet_Rerank
from modules.reranking.MDescAug import MDescAug
from modules.reranking.RerankwMDA import RerankwMDA
from test.config_gnd import config_gnd
from test.dataset import DataSet
from test.test_utils import extract_feature, test_revisitop

REVISION = "86946964b907e6f28a7264add2c15640fae30009"


def score(config, ranks):
    ordered = ranks.cpu().numpy()
    easy, medium, hard = test_revisitop(config, [1, 5, 10], [ordered] * 3)
    return [100 * float(result[0]) for result in (easy, medium, hard)]


def record_scores(output, baseline, reranked):
    rows = [
        ("rerank_off", baseline, (83.9, 67.7)),
        ("rerank_top400", reranked, (88.8, 77.1)),
        ("gain_pp", [b - a for a, b in zip(baseline, reranked)], (4.9, 9.4)),
    ]
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["setting", "measured_easy", "measured_medium", "measured_hard",
                         "paper_medium", "paper_hard"])
        for name, measured, paper in rows:
            writer.writerow([name, *(f"{v:.2f}" for v in measured), *paper])
            print(f"{name:15s} Medium {measured[1]:.2f}  Hard {measured[2]:.2f}")


def record_top5(output, config, initial, final):
    rankings = (
        ("rerank_off", initial[:5].cpu().numpy()),
        ("rerank_top400", final[:5].cpu().numpy()),
    )
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["query_image", "query_xmin", "query_ymin", "query_xmax",
                         "query_ymax", "setting", "rank", "gallery_image", "relevance"])
        for query_index, query_name in enumerate(config["qimlist"]):
            truth = config["gnd"][query_index]
            relevance_by_index = {}
            for relevance in ("easy", "hard", "junk"):
                for gallery_index in truth[relevance]:
                    relevance_by_index[int(gallery_index)] = relevance
            for setting, ranks in rankings:
                for position, gallery_index in enumerate(ranks[:, query_index], start=1):
                    gallery_name = config["imlist"][gallery_index]
                    relevance = relevance_by_index.get(int(gallery_index), "negative")
                    writer.writerow([query_name + config["qext"], *truth["bbx"],
                                     setting, position, gallery_name + config["ext"], relevance])


def rerank(gallery, queries, initial, batch_size):
    augment = MDescAug()
    reorder = RerankwMDA()
    ranked_batches = []
    for start in range(0, queries.shape[0], batch_size):
        batch = slice(start, start + batch_size)
        ranks = initial[:, batch]
        ranked_batches.append(reorder(ranks, *augment(gallery, queries[batch], ranks)))
    return torch.cat(ranked_batches, dim=1)


@torch.no_grad()
def evaluate(output_dir, rerank_batch_size):
    if not torch.cuda.is_available():
        raise SystemExit("当前环境没有检测到 CUDA。请用 GPU 模式开机，并选择带 CUDA 的 PyTorch 镜像。")
    if not WEIGHTS.is_file():
        raise SystemExit("缺少 R50 权重，请先运行 bash run.sh prepare。")
    check_weight(WEIGHTS)
    label_file = DATA / "gnd_roxford5k.pkl"
    if not label_file.is_file():
        raise SystemExit("缺少评测标注，请先运行 bash run.sh prepare。")
    missing = [name for name in read_labels(label_file) if not (DATA / "jpg" / name).is_file()]
    if missing:
        raise SystemExit(f"缺少 {len(missing)} 张图片，请重新运行 prepare")
    print(f"SuperGlobal {REVISION} | Python {sys.version.split()[0]}")
    print(f"torch {torch.__version__} | torchvision {torchvision.__version__} | "
          f"CUDA {torch.version.cuda} | GPU {torch.cuda.get_device_name(0)}")
    print("ROxford5k | RN50 | 3 scales | Top 400 | standard gallery")
    torch.backends.cudnn.benchmark = False
    started = time.monotonic()
    model = CVNet_Rerank(50, 2048, True).cuda().eval()
    load_checkpoint(str(WEIGHTS), model)

    if output_dir is None:
        dataset = DataSet(str(DATA.parent), DATA.name, label_file.name, "query", [1.0])
        image = torch.from_numpy(dataset[0][0]).unsqueeze(0).cuda()
        descriptor = model.extract_global_descriptor(image, True, True, True, 3)
        if descriptor.shape != (1, 2048) or not torch.isfinite(descriptor).all().item():
            raise SystemExit("单张查询图的特征形状或数值异常。")
        print("检查通过：GPU 已成功读取官方权重并提取一张查询图的 2048 维特征。")
        return

    def descriptors(split):
        print(f"提取特征 {split}")
        features = extract_feature(model, str(DATA.parent), DATA.name, label_file.name,
                                   split, [1.0], True, True, True, 3)
        return torch.from_numpy(features).cuda()

    queries = descriptors("query")
    gallery = descriptors("db")
    config = config_gnd(DATA.name, str(DATA.parent))
    initial = torch.argsort(-(gallery @ queries.T), dim=0)
    baseline = score(config, initial)
    print(f"初排完成。Medium {baseline[1]:.2f}  Hard {baseline[2]:.2f}")
    print(f"开始 Top 400 重排，每批至多 {rerank_batch_size} 个查询。")
    final = rerank(gallery, queries, initial, rerank_batch_size)
    record_scores(output_dir / "comparison.csv", baseline, score(config, final))
    record_top5(output_dir / "top5_retrieval.csv", config, initial, final)
    print(f"耗时 {(time.monotonic() - started)/60:.1f} 分钟。结果已存入 {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("output_dir", nargs="?", type=Path)
    mode.add_argument("--check", action="store_true")
    try:
        batch_size = int(os.environ.get("SG_RERANK_BATCH", "70"))
    except ValueError:
        parser.error("SG_RERANK_BATCH 必须是正整数。")
    if batch_size < 1:
        parser.error("SG_RERANK_BATCH 必须是正整数。")
    evaluate(parser.parse_args().output_dir, batch_size)

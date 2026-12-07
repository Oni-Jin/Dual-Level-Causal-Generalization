import json
import math
import shlex
from datetime import datetime, timezone
from pathlib import Path
from privacy import public_argument, public_metadata, public_path

class EvaluationTotals:
    """Accumulate sample-level classification results across batches/domains."""

    def __init__(self):
        self.num_samples = 0
        self.num_errors = 0
        self.num_top5_correct = 0
        self.cross_entropy_sum = 0.0

    def update(self, logits, target, mean_loss):
        batch_size = target.numel()
        mean_loss = float(mean_loss)
        if not math.isfinite(mean_loss):
            raise ValueError("Evaluation cross-entropy must be finite")
        self.num_samples += batch_size
        self.num_errors += int((logits.argmax(dim=1) != target).sum().item())
        top_k = min(5, logits.size(1))
        top5 = logits.topk(top_k, dim=1).indices.eq(target.unsqueeze(1))
        self.num_top5_correct += int(top5.any(dim=1).sum().item())
        self.cross_entropy_sum += mean_loss * batch_size

    def merge(self, other):
        self.num_samples += other.num_samples
        self.num_errors += other.num_errors
        self.num_top5_correct += other.num_top5_correct
        self.cross_entropy_sum += other.cross_entropy_sum

    def as_dict(self):
        if self.num_samples == 0:
            raise ValueError("Evaluation requires at least one sample")
        count = self.num_samples
        return {
            "num_samples": count,
            "num_errors": self.num_errors,
            "error_rate": self.num_errors / count,
            "acc1_percent": 100.0 * (count - self.num_errors) / count,
            "acc5_percent": 100.0 * self.num_top5_correct / count,
            "cross_entropy": self.cross_entropy_sum / count,
        }


def report_paths(save_dir, save_name):
    stem = "training_report_{}".format(save_name) if save_name else "training_report"
    directory = Path(save_dir)
    return directory / (stem + ".json"), directory / (stem + ".md")


def check_report_paths(paths):
    for path in paths:
        if path.exists():
            raise ValueError("Training report already exists: {}".format(path))


def invocation_metadata(argv, python_executable, working_directory, cuda_visible):
    argv = [public_argument(item, working_directory) for item in argv]
    python_executable = public_path(python_executable)
    # Interpreter labels must never retain a local virtualenv directory.
    python_executable = python_executable.replace("\\", "/").rsplit("/", 1)[-1]
    command = shlex.join([python_executable, *argv])
    if cuda_visible is not None:
        command = "CUDA_VISIBLE_DEVICES={} {}".format(
            shlex.quote(cuda_visible), command
        )
    return {
        "argv": list(argv),
        "python_executable": python_executable,
        "working_directory": ".",
        "cuda_visible_devices": cuda_visible,
        "reconstructed_command": command,
    }


def utc_now_iso():
    return datetime.now(timezone.utc).isoformat()


def _metric_row(domain, kind, metrics):
    return "| {} | {} | {:.6f} | {:.6f} | {:.6f} | {}/{} | {:.6f} |".format(
        domain, kind, metrics["acc1_percent"],
        metrics["acc5_percent"],
        metrics["cross_entropy"], metrics["num_errors"],
        metrics["num_samples"], metrics["error_rate"],
    )


def render_markdown(report):
    """Render the same report data that is saved in JSON."""
    lines = [
        "# 训练完成报告", "",
        "| 项目 | 结果 |", "| --- | --- |",
        "| 运行名称 | {} |".format(report["run_name"] or "(未命名)"),
        "| 阶段 | {} |".format(report["mode"]),
        "| 数据集 / 模型 | {} / {} |".format(
            report["data"]["dataset"], report["data"]["arch"]
        ),
        "| 训练源域 | {} |".format(", ".join(report["data"]["source_domains"])),
        "| 完成更新数 / 停止原因 | {} / {} |".format(
            report["training"]["completed_updates"],
            report["training"]["stop_reason"],
        ),
        "", "## 启动命令", "", "```sh",
        report["invocation"]["reconstructed_command"], "```", "",
        "## 评估结果", "",
        "错误率 = 错误样本数 / 实际评估样本数；表中错误率为 0–1 比例。", "",
        "| 域 | 类型 | Acc@1 (%) | Acc@5 (%) | 样本平均 CE | 错误数/总数 | 错误率 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    if report["mode"] == "stage1_auto_lr":
        for event in report["validation_history"]:
            for domain, metrics in event["per_domain"].items():
                lines.append(_metric_row(domain, "{} @{}".format(
                    event["kind"], event["update"]), metrics))
            lines.append(_metric_row("总体", "{} @{}".format(
                event["kind"], event["update"]), event["overall"]))
        lines.extend([
            "", "周期验证实际用于调度的值见 `scheduler_monitor` 和 `scheduler_metric`；"
            "`scheduler_loss` 保留逐域平均损失口径，可能与表中的样本平均 CE 不同。",
        ])
    elif report["final_evaluation"] is not None:
        final = report["final_evaluation"]
        for domain in final["domains"]:
            lines.append(_metric_row(domain, "target", final["per_domain"][domain]))
    else:
        lines.append("| — | 未指定目标域 | — | — | — | — | — |")

    sections = (
        ("启动信息", report["invocation"]),
        ("有效配置", report["effective_arguments"]),
        ("数据量", report["data"]),
        ("训练摘要", report["training"]),
        ("学习率", report["learning_rates"]),
        ("逐次验证记录", report["validation_history"]),
        ("最终评估明细", report["final_evaluation"]),
        ("运行时间", report["timing"]),
        ("模型与计划来源", report["model"]),
        ("输出文件", report["artifacts"]),
    )
    for title, value in sections:
        lines.extend([
            "", "## {}".format(title), "", "```json",
            json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False),
            "```",
        ])
    return "\n".join(lines) + "\n"


def write_reports(report, paths):
    """Create completed report files without replacing earlier runs."""
    json_path, markdown_path = paths
    check_report_paths(paths)
    report = public_metadata(report)
    json_text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    markdown_text = render_markdown(report)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    created = []
    try:
        for path, content in ((json_path, json_text), (markdown_path, markdown_text)):
            with path.open("x", encoding="utf-8") as stream:
                created.append(path)
                stream.write(content)
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise
    print("Training reports: {} and {}".format(public_path(json_path), public_path(markdown_path)))

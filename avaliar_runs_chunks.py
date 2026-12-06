"""Calcula métricas dos runs em chunks após convertê-los para documentos."""

import argparse
import importlib.util
import json
from pathlib import Path
import re
from urllib.request import urlretrieve

import pandas as pd

ROOT = Path(__file__).resolve().parent
DATASETS = ("normastcu", "ulysses")
METRICAS_URL = "https://raw.githubusercontent.com/carisio/ir-from-scratch/main/metricas.py"
STRATEGIES = (
    "Hierarchical Chunks",
    "Core Chunks + Full Context",
    "Core Chunks + Metadata",
    "Core Chunks + No Context",
)
MODELS = (
    ("bm25", "BM25"),
    ("text-embedding-3-small", "text-embedding-3-small"),
    ("jua-4b-mixed", "jua-4B-mixed"),
    ("qwen-4b", "Qwen3-Embedding-4B"),
)


def load_metricas():
    metricas_path = ROOT / "metricas.py"
    if not metricas_path.is_file():
        download_path = ROOT / "metricas.py.download"
        print(f"metricas.py não encontrado; baixando de {METRICAS_URL}")
        try:
            urlretrieve(METRICAS_URL, download_path)
            download_path.replace(metricas_path)
        except Exception as error:
            download_path.unlink(missing_ok=True)
            raise RuntimeError(f"Não foi possível baixar metricas.py de {METRICAS_URL}") from error

    spec = importlib.util.spec_from_file_location("project_metricas", metricas_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Não foi possível carregar {metricas_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.metricas


def load_qrels(dataset):
    path = ROOT / dataset / f"{dataset}_qrels_test.jsonl"
    qrels = pd.read_json(path, lines=True).rename(
        columns={"query-id": "QUERY_KEY", "corpus-id": "DOC_KEY", "score": "SCORE"}
    )
    qrels["QUERY_KEY"] = qrels["QUERY_KEY"].astype(str)
    qrels["DOC_KEY"] = qrels["DOC_KEY"].astype(str)
    return qrels


def rank_documents(run_path):
    run = json.loads(run_path.read_text(encoding="utf-8"))
    rows = []

    for query, chunks in run.items():
        ordered_chunks = sorted(chunks.items(), key=lambda item: float(item[1]), reverse=True)
        documents = []
        seen = set()
        for chunk_id, _score in ordered_chunks:
            document = str(chunk_id).split("::", 1)[0]
            if document not in seen:
                seen.add(document)
                documents.append(document)
        for rank, document in enumerate(documents, start=1):
            rows.append({"QUERY_KEY": str(query), "DOC_KEY": document, "RANK": rank})

    return pd.DataFrame(rows, columns=["QUERY_KEY", "DOC_KEY", "RANK"])


def evaluate_run(dataset, run_path, ks, qrels, metricas_function):
    run = rank_documents(run_path)
    metrics_by_query = metricas_function(
        resultado_pesquisa=run,
        qrels=qrels,
        col_resultado_query_key="QUERY_KEY",
        col_resultado_doc_key="DOC_KEY",
        col_resultado_rank="RANK",
        col_qrels_query_key="QUERY_KEY",
        col_qrels_doc_key="DOC_KEY",
        col_qrels_score="SCORE",
        k=ks,
        debug=False,
    )
    means = metrics_by_query.drop(columns=["QUERY_KEY"], errors="ignore").mean(numeric_only=True)
    means.index = [
        name.replace("AP@", "MAP@", 1) if name.startswith("AP@") else name
        for name in means.index
    ]
    run_key = run_path.relative_to(ROOT).as_posix()
    return run_key, {
        "dataset": dataset,
        "metricas": metrics_by_query.to_dict(orient="records"),
        "medias": means.to_dict(),
        "k": ks,
    }


def consolidated_markdown(results, ks, decimals):
    lines = ["# Métricas consolidadas", ""]
    metric_names = []
    for k in ks:
        metric_names.extend([f"P@{k}", f"MAP@{k}", f"R@{k}", f"nDCG@{k}", f"MRR@{k}"])
    metric_names.append("MRR")

    for dataset in DATASETS:
        dataset_runs = {
            run: result for run, result in results.items()
            if result["dataset"] == dataset
        }
        if not dataset_runs:
            continue

        lines.extend([f"## {dataset}", ""])
        for strategy in STRATEGIES:
            rows = {}
            for run, result in dataset_runs.items():
                filename = re.sub(r"[^a-z0-9]", "", Path(run).stem.lower())
                model_dir = Path(run).parent.name.lower()
                if "hier" in filename:
                    run_strategy = "Hierarchical Chunks"
                elif "semhistorico" in filename or "nocontext" in filename:
                    run_strategy = "Core Chunks + No Context"
                elif "titulo" in filename and "ementa" in filename:
                    run_strategy = "Core Chunks + Metadata"
                elif "historico" in filename or "fullcontext" in filename:
                    run_strategy = "Core Chunks + Full Context"
                else:
                    raise ValueError(f"Não foi possível identificar a estratégia de {run}")

                if model_dir not in dict(MODELS):
                    raise ValueError(f"Não foi possível identificar o modelo de {run}")
                if run_strategy == strategy:
                    rows[model_dir] = result["medias"]

            lines.extend([f"### {strategy}", "", "| Modelo | " + " | ".join(metric_names) + " |"])
            lines.append("| --- | " + " | ".join("---:" for _ in metric_names) + " |")
            for model_key, model_label in MODELS:
                means = rows.get(model_key, {})
                values = [
                    f"{means[name]:.{decimals}f}" if name in means else "--"
                    for name in metric_names
                ]
                lines.append(f"| {model_label} | " + " | ".join(values) + " |")
            lines.append("")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, action="append", help="Dataset a avaliar; pode repetir")
    parser.add_argument("--k", type=int, nargs="+", default=[10], help="Valores de k (padrão: 10)")
    parser.add_argument(
        "--saida", type=Path, default=ROOT / "resultados_metricas_runs.json",
        help="Arquivo JSON de saída",
    )
    parser.add_argument(
        "--saida-md", type=Path, default=ROOT / "resultados_metricas_runs_consolidadas.md",
        help="Arquivo Markdown consolidado de saída",
    )
    parser.add_argument("--decimais", type=int, default=3, help="Casas decimais no Markdown (padrão: 3)")
    args = parser.parse_args()
    if any(k < 1 for k in args.k):
        parser.error("Todos os valores de --k devem ser positivos")
    if args.decimais < 0:
        parser.error("--decimais não pode ser negativo")
    ks = list(dict.fromkeys(args.k))
    metricas_function = load_metricas()

    results = {}
    for dataset in args.dataset or DATASETS:
        qrels = load_qrels(dataset)
        runs = sorted((ROOT / dataset / "runs").rglob("*.json"))
        print(f"{dataset}: {len(runs)} runs; {qrels['QUERY_KEY'].nunique()} queries; k={ks}")

        for run_path in runs:
            run_key, result = evaluate_run(dataset, run_path, ks, qrels, metricas_function)
            results[run_key] = result
            summary = ", ".join(f"{name}={value:.6f}" for name, value in result["medias"].items())
            print(f"{run_key}: {summary}")

    output = args.saida if args.saida.is_absolute() else ROOT / args.saida
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown_output = args.saida_md if args.saida_md.is_absolute() else ROOT / args.saida_md
    markdown_output.parent.mkdir(parents=True, exist_ok=True)
    markdown_output.write_text(consolidated_markdown(results, ks, args.decimais) + "\n", encoding="utf-8")
    print(f"\nResultados detalhados salvos em {output}")
    print(f"Tabela consolidada salva em {markdown_output}")


if __name__ == "__main__":
    main()

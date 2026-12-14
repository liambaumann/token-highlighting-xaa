# minimal check of Integrated Gradients (IG) as a token scoring method for LUAR, compared with the
# saved LUAR occlusion scores (n = 1, doc_mean) of the same comments. No signatures, no matching.
# Run from the repo root: python -m integrated_gradients.check
#
# Comments: each author's first comment, in plan order, of the latest complete signature scores
# series (darkreddit val). IG input is the comment's word embeddings; the baseline replaces every
# content token's embedding with the comment's doc_mean vector (<s> and </s> keep theirs); the
# forward function is LUAR (from embeddings, gradient-enabled) followed by cosine similarity to
# the author's cached centroid. Token score = attribution summed over the embedding dimensions.
# Writes results/integrated_gradients/.../check_{timestamp}.json and .md, nothing overwritten.

import time
script_start = time.time()

import os
import json
from datetime import datetime
import torch
from scipy.stats import spearmanr
from captum.attr import IntegratedGradients
import config
import model as luar
from model import (
    tokenizer, word_embeddings, device,
    embed_episode_from_embeds, embed_episode_from_embeds_grad, embed_variants_doc_mean,
)
from data import DATASETS, load_authors, load_jsonl_by_author, get_centroids
from scoring import tokenize
from runs import results_dir, load_runs, series_documents

EXPECTED_SETTINGS = {"DATASET": "darkreddit", "MODEL": "luar-mud", "MODE": "plain", "PERTURBATION": "doc_mean"}
SPLIT = "val"
SCORES_ROOT = "results/signature"
SCORES_PREFIX = "scores_"
RESULTS_ROOT = "results/integrated_gradients"
CENTROIDS_CACHE = "centroids.pt"

N_STEPS = 32
IG_METHOD = "gausslegendre"  # captum's default
# scaled inputs per forward/backward pass; only splits the work, does not change the result
INTERNAL_BATCH_SIZE = 8
TOP_K = 10

EMBED_TOLERANCE = 1e-5
SIMILARITY_TOLERANCE = 1e-5


def check_settings():
    actual = {name: getattr(config, name) for name in EXPECTED_SETTINGS}
    if actual != EXPECTED_SETTINGS:
        raise ValueError(f"integrated_gradients.check needs config {EXPECTED_SETTINGS}, got {actual}")


def latest_complete_series(runs):
    # (series id, its runs oldest first) for the most recent series that has a complete run
    for series in reversed(list(dict.fromkeys(run["series"] for run in runs))):
        series_runs = [run for run in runs if run["series"] == series]
        if any(run["complete"] for run in series_runs):
            return series, series_runs
    raise ValueError("no complete scores series found")


def first_comment_per_author(series_runs):
    # each author's first (author, doc_index) in the series' plan order
    plan = series_runs[-1]["plan"]
    firsts = {}
    for author, doc_index in plan:
        firsts.setdefault(author, doc_index)
    return list(firsts.items())


def similarity(embedding, centroid):
    return torch.nn.functional.cosine_similarity(embedding, centroid.unsqueeze(0), dim=1)


def luar_doc_mean_all_replaced(input_ids, attention_mask):
    # runs model.embed_variants_doc_mean with every content position dropped, and captures the
    # inputs_embeds it hands to embed_episode_from_embeds, i.e. the sequence with doc_mean_vec
    # at every content position; returns (that sequence (L, H), the embedding it gives (1, 512))
    num_tokens = input_ids.shape[1]
    captured = []

    def capturing(inputs_embeds, mask):
        captured.append(inputs_embeds.detach().clone())
        return embed_episode_from_embeds(inputs_embeds, mask)

    original = luar.embed_episode_from_embeds
    luar.embed_episode_from_embeds = capturing
    try:
        with torch.no_grad():
            embedding = embed_variants_doc_mean(input_ids, attention_mask, [[0, num_tokens - 1]])
    finally:
        luar.embed_episode_from_embeds = original
    return captured[0][0, 0], embedding


def top_positions(scores, positions, k):
    # the k positions with the highest score, ties by position
    return sorted(positions, key=lambda p: (-scores[p], p))[:k]


def check_comment(author, doc_index, text, saved_doc, centroid):
    input_ids, attention_mask = tokenize(text)
    token_ids = input_ids[0].tolist()
    if token_ids != saved_doc["token_ids"]:
        raise ValueError(f"{author}, comment {doc_index}: token ids differ from the saved scores file")
    num_tokens = len(token_ids)
    content_positions = list(range(1, num_tokens - 1))

    input_ids = input_ids.to(device)
    mask = attention_mask.to(device)
    centroid = centroid.to(device)

    # IG input: the comment's word embeddings (1, L, H)
    with torch.no_grad():
        inputs = word_embeddings(input_ids)

        # baseline: doc_mean_vec at every content position, computed as embed_variants_doc_mean does
        content_ids_t = torch.tensor([token_ids[p] for p in content_positions], device=device)
        doc_mean_vec = word_embeddings(content_ids_t).mean(dim=0)
        baseline = inputs.clone()
        baseline[0, 1:num_tokens - 1] = doc_mean_vec

    def forward(embeds):
        # embeds: (N, L, H) -> (N,) cosine similarity of LUAR's embedding to the author centroid
        n = embeds.shape[0]
        episode = embed_episode_from_embeds_grad(embeds.unsqueeze(1), mask.expand(n, -1).unsqueeze(1))
        return similarity(episode, centroid)

    # verification: gradient-enabled function == embed_episode_from_embeds
    with torch.no_grad():
        nograd_embedding = embed_episode_from_embeds(inputs.unsqueeze(1), mask.unsqueeze(1))
        grad_embedding = embed_episode_from_embeds_grad(inputs.unsqueeze(1), mask.unsqueeze(1)).cpu()
        base_similarity = similarity(nograd_embedding.to(device), centroid).item()
        baseline_similarity = similarity(
            embed_episode_from_embeds(baseline.unsqueeze(1), mask.unsqueeze(1)).to(device), centroid
        ).item()
    grad_vs_nograd = (grad_embedding - nograd_embedding).abs().max().item()
    if grad_vs_nograd >= EMBED_TOLERANCE:
        raise ValueError(f"{author}, comment {doc_index}: gradient-enabled embedding differs by {grad_vs_nograd}")

    # verification: baseline == embed_variants_doc_mean's all-replaced sequence, and its similarity
    luar_sequence, luar_embedding = luar_doc_mean_all_replaced(input_ids, mask)
    baseline_sequence_diff = (luar_sequence - baseline[0]).abs().max().item()
    doc_mean_diff = (luar_sequence[1:num_tokens - 1] - doc_mean_vec).abs().max().item()
    luar_baseline_similarity = similarity(luar_embedding.to(device), centroid).item()
    baseline_similarity_diff = abs(luar_baseline_similarity - baseline_similarity)
    if doc_mean_diff != 0.0 or baseline_sequence_diff != 0.0:
        raise ValueError(f"{author}, comment {doc_index}: baseline differs from embed_variants_doc_mean's "
                         f"(doc_mean {doc_mean_diff}, sequence {baseline_sequence_diff})")
    if baseline_similarity_diff >= SIMILARITY_TOLERANCE:
        raise ValueError(f"{author}, comment {doc_index}: baseline similarity {baseline_similarity} differs from "
                         f"LUAR's all-replaced similarity {luar_baseline_similarity}")

    ig = IntegratedGradients(forward)
    attributions, delta = ig.attribute(
        inputs, baselines=baseline, n_steps=N_STEPS, method=IG_METHOD,
        internal_batch_size=INTERNAL_BATCH_SIZE, return_convergence_delta=True,
    )
    ig_scores = attributions[0].sum(dim=-1).detach().cpu().tolist()
    completeness_error = delta.item()

    # verification: <s> and </s> get exactly 0
    if ig_scores[0] != 0.0 or ig_scores[-1] != 0.0:
        raise ValueError(f"{author}, comment {doc_index}: IG scores of <s>/</s> are {ig_scores[0]}, {ig_scores[-1]}")

    occlusion = saved_doc["scores"]
    if len(content_positions) >= 2:
        rho = spearmanr([ig_scores[p] for p in content_positions],
                        [occlusion[p] for p in content_positions]).statistic
        rank_correlation = None if rho != rho else float(rho)
    else:
        rank_correlation = None

    ig_top = top_positions(ig_scores, content_positions, TOP_K)
    occlusion_order = top_positions(occlusion, content_positions, len(content_positions))
    occlusion_rank = {p: rank for rank, p in enumerate(occlusion_order, start=1)}
    shared_top = len(set(ig_top) & set(occlusion_order[:TOP_K]))

    tokens = tokenizer.convert_ids_to_tokens(token_ids)
    return {
        "author": author,
        "doc_index": doc_index,
        "num_content_tokens": len(content_positions),
        "tokens": tokens,
        "ig_scores": ig_scores,
        "occlusion_scores": occlusion,
        "base_similarity": base_similarity,
        "saved_base_similarity": saved_doc["base_similarity"],
        "baseline_similarity": baseline_similarity,
        "completeness_error": completeness_error,
        "ig_sum": sum(ig_scores),
        "rank_correlation": rank_correlation,
        f"shared_top{TOP_K}": shared_top,
        f"ig_top{TOP_K}": [
            {"position": p, "token": tokens[p], "ig_score": ig_scores[p],
             "occlusion_score": occlusion[p], "occlusion_rank": occlusion_rank[p]}
            for p in ig_top
        ],
        "verification": {
            "grad_vs_nograd_embedding_max_abs_diff": grad_vs_nograd,
            "doc_mean_vec_max_abs_diff": doc_mean_diff,
            "baseline_sequence_max_abs_diff": baseline_sequence_diff,
            "luar_all_replaced_similarity": luar_baseline_similarity,
            "baseline_similarity_abs_diff": baseline_similarity_diff,
            "ig_score_bos": ig_scores[0],
            "ig_score_eos": ig_scores[-1],
        },
    }


def md_token(token):
    # token in a markdown table cell, as on the subtoken pages (Ġ, Ċ, ĊĊ shown as is)
    token = token.replace("|", "\\|")
    if "`" in token:
        return f"`` {token} ``"
    return f"`{token}`"


def fmt(value, digits=4):
    return "–" if value is None else f"{value:.{digits}f}"


def write_markdown(path, result):
    lines = [f"# IG check {result['timestamp']}", ""]
    lines += [
        "| comment | content tokens | completeness error | rank correlation | shared top 10 |",
        "|---|---:|---:|---:|---:|",
    ]
    for doc in result["comments"]:
        lines.append(f"| {doc['author']}, {doc['doc_index']} | {doc['num_content_tokens']} | "
                     f"{doc['completeness_error']:.2e} | {fmt(doc['rank_correlation'], 3)} | "
                     f"{doc[f'shared_top{TOP_K}']} |")
    for doc in result["comments"]:
        lines += ["", f"## {doc['author']}, comment {doc['doc_index']}", ""]
        lines += [
            "| token | IG score | LUAR occlusion score | LUAR occlusion rank |",
            "|---|---:|---:|---:|",
        ]
        for row in doc[f"ig_top{TOP_K}"]:
            lines.append(f"| {md_token(row['token'])} | {row['ig_score']:.4f} | "
                         f"{row['occlusion_score']:.4f} | {row['occlusion_rank']} |")
    with open(path, "x", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    check_settings()
    started_at = datetime.now()
    timestamp = f"{started_at:%Y%m%d-%H%M%S}"

    authors = load_authors(config.DATASET)
    centroids_path = os.path.join(config.CACHE_DIR, CENTROIDS_CACHE)
    if not os.path.exists(centroids_path):
        raise FileNotFoundError(f"cached centroids {centroids_path} not found")
    centroids = get_centroids(config.DATASET, authors)

    scores_dir = results_dir(SCORES_ROOT, config.DATASET, config.PERTURBATION, config.MODEL_MODE_NAME)
    series, series_runs = latest_complete_series(load_runs(scores_dir, SCORES_PREFIX))
    if series_runs[-1]["settings"]["split"] != SPLIT:
        raise ValueError(f"scores series {series} is split {series_runs[-1]['settings']['split']!r}, not {SPLIT!r}")
    saved_docs = {(doc["author"], doc["doc_index"]): doc for doc in series_documents(series_runs)}
    comments = first_comment_per_author(series_runs)
    print(f"scores series {series}: {[run['file'] for run in series_runs]}, {len(comments)} comments")

    texts_by_author = load_jsonl_by_author(DATASETS[config.DATASET][SPLIT])

    out_dir = results_dir(RESULTS_ROOT, config.DATASET, config.PERTURBATION, config.MODEL_MODE_NAME)
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, f"check_{timestamp}.json")
    md_path = os.path.join(out_dir, f"check_{timestamp}.md")
    for path in (json_path, md_path):
        if os.path.exists(path):
            raise FileExistsError(path)

    results = []
    for author, doc_index in comments:
        doc_start = time.time()
        doc = check_comment(author, doc_index, texts_by_author[author][doc_index],
                            saved_docs[(author, doc_index)], centroids[author])
        doc["seconds"] = time.time() - doc_start
        results.append(doc)
        print(f"{author}, comment {doc_index}, {doc['num_content_tokens']} tokens: {doc['seconds']:.1f}s, "
              f"completeness error {doc['completeness_error']:.2e}, rank correlation {fmt(doc['rank_correlation'], 3)}, "
              f"shared top {TOP_K} {doc[f'shared_top{TOP_K}']}")

    result = {
        "experiment": "integrated_gradients_check",
        "timestamp": timestamp,
        "started_at": started_at.isoformat(timespec="seconds"),
        "dataset": config.DATASET,
        "model": config.MODEL,
        "mode": config.MODE,
        "perturbation": config.PERTURBATION,
        "settings": {
            "split": SPLIT,
            "centroids": centroids_path,
            "n_steps": N_STEPS,
            "method": IG_METHOD,
            "internal_batch_size": INTERNAL_BATCH_SIZE,
            "baseline": "content token embeddings replaced by doc_mean (as embed_variants_doc_mean), <s> and </s> kept",
            "forward": "embed_episode_from_embeds_grad, cosine similarity to the author centroid",
            "token_score": "attribution summed over embedding dimensions",
            "completeness_error": "captum convergence delta: sum(token scores) - (f(input) - f(baseline))",
            "rank_correlation": "Spearman over content tokens, IG vs saved LUAR occlusion",
            "top_k": TOP_K,
            "device": device,
        },
        "scores_series": series,
        "scores_files": [run["file"] for run in series_runs],
        "comments": results,
        "seconds": time.time() - script_start,
    }
    with open(json_path, "x") as f:
        json.dump(result, f)
    write_markdown(md_path, result)
    print(f"\nsaved {json_path}\nsaved {md_path}\ntotal {result['seconds']:.0f}s")


if __name__ == "__main__":
    main()

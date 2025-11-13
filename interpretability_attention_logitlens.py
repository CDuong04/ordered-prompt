"""
TransformerLens Interpretability: Attention Patterns & Logit Lens
Comparing sorted_ascending vs sorted_descending orderings

This script investigates WHY sorted_ascending (83.5%) vastly outperforms
sorted_descending (16%) using:
1. Attention pattern analysis - where does the model look?
2. Logit lens - when does the model form its prediction?
"""

import random
from collections import defaultdict
from typing import Dict, List, Tuple
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datasets import load_dataset, concatenate_datasets
from transformer_lens import HookedTransformer
from transformer_lens.utils import get_act_name

# ---------------------- Config ----------------------
train_file = "data/dbpedia/train_hierarchical.jsonl"
test_file = "data/dbpedia/test_hierarchical.jsonl"
shots_per_label = 10
label_values = (0, 1, 2)
k_examples = shots_per_label * len(label_values)
num_test_instances = 10  # Fewer examples for detailed analysis
random_seed = 42

print(f"[CFG] shots={k_examples} tests={num_test_instances}")

# ---------------------- Load model with TransformerLens ----------------------
print("[Load] Loading GPT-2 with TransformerLens")
model = HookedTransformer.from_pretrained(
    "gpt2",
    device="cuda" if torch.cuda.is_available() else "cpu",
    dtype=torch.float32,  # Use float32 for better numerical stability in analysis
)
tokenizer = model.tokenizer
device = model.cfg.device
print(f"[Load] Model loaded on device: {device}")
print(f"[Model] Layers: {model.cfg.n_layers}, Heads: {model.cfg.n_heads}")

# ---------------------- Load dataset ----------------------
print("[Load] DBPEDIA hierarchical dataset")
dataset_full = load_dataset(
    "json",
    data_files={"train": train_file, "test": test_file},
)

demo_source_data = dataset_full["train"]
test_source_data = dataset_full["test"]
print(f"[Info] demos={len(demo_source_data)} tests={len(test_source_data)}")

full_for_vocab = concatenate_datasets([demo_source_data, test_source_data])
all_l3 = sorted(set(full_for_vocab["l3"]))
print(f"[Vocab] L3 labels: {len(all_l3)}")

# ---------------------- Token map helpers ----------------------
def build_label_token_map(label_list, tokenizer):
    mapping = {}
    for label in label_list:
        with_space = tokenizer.encode(" " + label)
        no_space = tokenizer.encode(label)
        if with_space and len(with_space) == 1:
            mapping[label] = with_space[0]
        elif no_space and len(no_space) == 1:
            mapping[label] = no_space[0]
        elif with_space:
            mapping[label] = with_space[0]
        elif no_space:
            mapping[label] = no_space[0]
    return mapping

l3_token_map = build_label_token_map(all_l3, tokenizer)
print(f"[Tokenizable] L3: {len(l3_token_map)}/{len(all_l3)}")

# ---------------------- Prompt formatting ----------------------
def format_dbpedia_prompt(test_row, demos):
    """Format prompt matching the original experiment"""
    parts = []
    for demo in demos:
        parts.append(
            f"Text: {demo['text']}\n"
            f"Level 1: {demo['l1']}\n"
            f"Question: What is the Level 3 category?\n"
            f"Answer: {demo['l3']}"
        )
    parts.append(
        f"Text: {test_row['text']}\n"
        f"Level 1: {test_row['l1']}\n"
        f"Question: What is the Level 3 category?\n"
        f"Answer:"
    )
    return "\n\n".join(parts).strip() + " "

# ---------------------- Demo sampling (from original code) ----------------------
def prepare_demo_lookup(dataset):
    by_l1 = defaultdict(list)
    by_l1_l2 = defaultdict(list)
    for idx in range(len(dataset)):
        row = dataset[idx]
        entry = {
            "text": row["text"],
            "l1": row["l1"],
            "l2": row["l2"],
            "l3": row["l3"],
            "_dataset_index": idx,
        }
        by_l1[entry["l1"]].append(entry)
        by_l1_l2[(entry["l1"], entry["l2"])].append(entry)

    label0_cache = {}
    for l1_val in by_l1:
        others = []
        for other_l1, rows in by_l1.items():
            if other_l1 != l1_val:
                others.extend(rows)
        label0_cache[l1_val] = others
    return by_l1, by_l1_l2, label0_cache

def sample_labelled_demos(test_row, by_l1, by_l1_l2, label0_cache, samples_per_label):
    test_l1 = test_row["l1"]
    test_l2 = test_row["l2"]

    label2_pool = by_l1_l2.get((test_l1, test_l2), [])
    label1_pool = [row for row in by_l1.get(test_l1, []) if row["l2"] != test_l2]
    label0_pool = label0_cache.get(test_l1, [])

    pools = {2: label2_pool, 1: label1_pool, 0: label0_pool}
    for label, pool in pools.items():
        if len(pool) < samples_per_label:
            return None
    return {label: random.sample(pool, samples_per_label) for label, pool in pools.items()}

def instantiate_order(label_sequence, labelled_samples):
    counters = {label: 0 for label in label_values}
    ordered = []
    for label in label_sequence:
        idx = counters[label]
        ordered.append(labelled_samples[label][idx])
        counters[label] += 1
    return ordered

# ---------------------- Prepare test instances ----------------------
by_l1, by_l1_l2, label0_cache = prepare_demo_lookup(demo_source_data)
random.seed(random_seed)

# Sample test instances
candidate_indices = list(range(len(test_source_data)))
random.shuffle(candidate_indices)
sampled_demos_by_test = {}
test_row_cache = {}

for idx in candidate_indices:
    if len(sampled_demos_by_test) >= num_test_instances:
        break
    raw_row = test_source_data[idx]
    test_row = {key: raw_row[key] for key in ("text", "l1", "l2", "l3")}
    sampled = sample_labelled_demos(test_row, by_l1, by_l1_l2, label0_cache, shots_per_label)
    if sampled is None:
        continue
    sampled_demos_by_test[idx] = sampled
    test_row_cache[idx] = test_row

selected_test_indices = list(sampled_demos_by_test.keys())
print(f"[Select] Prepared {len(selected_test_indices)} test instances")

# Define orderings to compare
ascending_order = [0] * shots_per_label + [1] * shots_per_label + [2] * shots_per_label
descending_order = [2] * shots_per_label + [1] * shots_per_label + [0] * shots_per_label

# ---------------------- Run model with caching ----------------------
def run_with_cache(prompt_str, cache_names):
    """Run model and cache specified activations"""
    tokens = model.to_tokens(prompt_str)
    with torch.no_grad():
        logits, cache = model.run_with_cache(tokens, names_filter=lambda name: name in cache_names)
    return tokens, logits, cache

def get_prediction(logits, token_map):
    """Get prediction from final position logits"""
    last_logits = logits[0, -1, :]
    label_logits = {label: last_logits[token].item() for label, token in token_map.items()}
    prediction = max(label_logits.items(), key=lambda x: x[1])[0]
    return prediction, label_logits

# ---------------------- Analysis Functions ----------------------

def analyze_attention_patterns(test_idx, test_row, labelled_samples):
    """
    Analyze attention patterns for ascending vs descending orderings.
    Focus on: where does the final token attend?
    """
    print(f"\n{'='*80}")
    print(f"Test Instance {test_idx}: {test_row['l1']} -> {test_row['l2']} -> {test_row['l3']}")
    print(f"{'='*80}")

    results = {}

    for order_name, label_sequence in [("ascending", ascending_order), ("descending", descending_order)]:
        ordered_demos = instantiate_order(label_sequence, labelled_samples)
        prompt = format_dbpedia_prompt(test_row, ordered_demos)

        # Cache all attention patterns
        cache_names = [get_act_name("pattern", layer) for layer in range(model.cfg.n_layers)]
        tokens, logits, cache = run_with_cache(prompt, cache_names)

        # Get prediction
        prediction, label_logits = get_prediction(logits, l3_token_map)
        correct = prediction == test_row["l3"]

        print(f"\n[{order_name.upper()}] Prediction: {prediction} (Gold: {test_row['l3']}) - {'✓' if correct else '✗'}")

        # Analyze attention from final token
        final_pos = tokens.shape[1] - 1

        # Find demo boundaries in token sequence
        demo_boundaries = []
        current_pos = 0
        prompt_parts = prompt.split("\n\n")
        for i, part in enumerate(prompt_parts[:-1]):  # Exclude test example
            part_tokens = model.to_tokens(part + "\n\n", prepend_bos=False)
            demo_boundaries.append((current_pos, current_pos + part_tokens.shape[1], i))
            current_pos += part_tokens.shape[1]

        # Average attention to each demo across all heads and layers
        demo_attention_by_layer = np.zeros((model.cfg.n_layers, len(demo_boundaries)))

        for layer in range(model.cfg.n_layers):
            patterns = cache[get_act_name("pattern", layer)][0]  # [n_heads, seq_len, seq_len]
            final_attn = patterns[:, final_pos, :]  # [n_heads, seq_len]

            for demo_idx, (start, end, label) in enumerate(demo_boundaries):
                # Average attention across this demo's tokens, then across heads
                demo_attn = final_attn[:, start:end].mean(dim=1).mean(dim=0).item()
                demo_attention_by_layer[layer, demo_idx] = demo_attn

        # Aggregate by label type (0, 1, 2)
        label_attention_by_layer = np.zeros((model.cfg.n_layers, 3))
        for layer in range(model.cfg.n_layers):
            for demo_idx, (_, _, demo_label_idx) in enumerate(demo_boundaries):
                label_type = label_sequence[demo_label_idx]
                label_attention_by_layer[layer, label_type] += demo_attention_by_layer[layer, demo_idx]

        # Normalize by count (10 demos per label)
        label_attention_by_layer /= shots_per_label

        results[order_name] = {
            "prediction": prediction,
            "correct": correct,
            "label_logits": label_logits,
            "tokens": tokens,
            "cache": cache,
            "demo_boundaries": demo_boundaries,
            "label_sequence": label_sequence,
            "demo_attention_by_layer": demo_attention_by_layer,
            "label_attention_by_layer": label_attention_by_layer,
        }

        print(f"Average attention to label types (across all layers):")
        avg_across_layers = label_attention_by_layer.mean(axis=0)
        for label_type in [0, 1, 2]:
            print(f"  Label {label_type} (affinity): {avg_across_layers[label_type]:.4f}")

    return results

def analyze_logit_lens(test_idx, test_row, labelled_samples):
    """
    Analyze when predictions form using logit lens.
    Apply unembed at each layer to see prediction evolution.
    """
    print(f"\n{'='*80}")
    print(f"LOGIT LENS - Test Instance {test_idx}")
    print(f"{'='*80}")

    results = {}

    for order_name, label_sequence in [("ascending", ascending_order), ("descending", descending_order)]:
        ordered_demos = instantiate_order(label_sequence, labelled_samples)
        prompt = format_dbpedia_prompt(test_row, ordered_demos)

        # Cache residual stream at each layer
        cache_names = [get_act_name("resid_post", layer) for layer in range(model.cfg.n_layers)]
        tokens, logits, cache = run_with_cache(prompt, cache_names)

        final_pos = tokens.shape[1] - 1

        # Get predictions at each layer
        layer_predictions = []
        layer_logits_for_labels = []

        for layer in range(model.cfg.n_layers):
            resid = cache[get_act_name("resid_post", layer)][0, final_pos, :]  # [d_model]

            # Apply layer norm and unembed (this is the "logit lens")
            normalized_resid = model.ln_final(resid)
            layer_logits = model.unembed(normalized_resid)  # [vocab_size]

            # Get logits for our labels
            label_logits = {label: layer_logits[token].item() for label, token in l3_token_map.items()}
            prediction = max(label_logits.items(), key=lambda x: x[1])[0]

            layer_predictions.append(prediction)
            layer_logits_for_labels.append(label_logits)

        # Final prediction (should match last layer)
        final_prediction, final_label_logits = get_prediction(logits, l3_token_map)

        print(f"\n[{order_name.upper()}] Prediction evolution through layers:")
        print(f"Gold: {test_row['l3']}")

        # Show when prediction becomes correct
        correct_layers = [i for i, pred in enumerate(layer_predictions) if pred == test_row['l3']]
        if correct_layers:
            print(f"Correct from layer: {correct_layers[0]}")
        else:
            print(f"Never predicts correctly!")

        # Show prediction at key layers
        key_layers = [0, model.cfg.n_layers // 4, model.cfg.n_layers // 2,
                      3 * model.cfg.n_layers // 4, model.cfg.n_layers - 1]
        for layer in key_layers:
            pred = layer_predictions[layer]
            marker = "✓" if pred == test_row['l3'] else "✗"
            print(f"  Layer {layer:2d}: {pred} {marker}")

        results[order_name] = {
            "layer_predictions": layer_predictions,
            "layer_logits": layer_logits_for_labels,
            "final_prediction": final_prediction,
            "gold": test_row['l3'],
        }

    return results

# ---------------------- Visualization ----------------------

def plot_attention_comparison(attention_results, test_idx):
    """Plot attention patterns comparing ascending vs descending"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax_idx, order_name in enumerate(["ascending", "descending"]):
        data = attention_results[order_name]["label_attention_by_layer"]

        im = axes[ax_idx].imshow(data.T, aspect='auto', cmap='viridis', vmin=0, vmax=data.max())
        axes[ax_idx].set_xlabel('Layer')
        axes[ax_idx].set_ylabel('Label Type (Affinity)')
        axes[ax_idx].set_yticks([0, 1, 2])
        axes[ax_idx].set_yticklabels(['0 (Different L1)', '1 (Same L1)', '2 (Same L1+L2)'])
        axes[ax_idx].set_title(f'{order_name.capitalize()}\n'
                               f'Pred: {attention_results[order_name]["prediction"]} '
                               f'{"✓" if attention_results[order_name]["correct"] else "✗"}')
        plt.colorbar(im, ax=axes[ax_idx], label='Avg Attention from Final Token')

    plt.suptitle(f'Attention to Demo Examples by Label Type - Test {test_idx}')
    plt.tight_layout()
    plt.savefig(f'attention_comparison_test_{test_idx}.png', dpi=150, bbox_inches='tight')
    print(f"[Saved] attention_comparison_test_{test_idx}.png")
    plt.close()

def plot_logit_lens_comparison(logitlens_results, test_idx):
    """Plot logit lens showing prediction evolution"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Get the top-3 labels that appear in predictions
    all_labels = set()
    for order_name in ["ascending", "descending"]:
        all_labels.update(logitlens_results[order_name]["layer_predictions"])

    gold = logitlens_results["ascending"]["gold"]
    if gold not in all_labels:
        all_labels.add(gold)

    # Limit to gold + top 2 most common predictions
    labels_to_plot = list(all_labels)[:3] if len(all_labels) <= 3 else [gold] + list(all_labels - {gold})[:2]

    for ax_idx, order_name in enumerate(["ascending", "descending"]):
        layer_logits = logitlens_results[order_name]["layer_logits"]

        # Extract logit values for selected labels across layers
        layers = list(range(len(layer_logits)))
        for label in labels_to_plot:
            logit_values = [layer_logits[layer].get(label, float('-inf')) for layer in layers]
            linestyle = '-' if label == gold else '--'
            linewidth = 2.5 if label == gold else 1.5
            axes[ax_idx].plot(layers, logit_values, label=label, linestyle=linestyle, linewidth=linewidth)

        axes[ax_idx].set_xlabel('Layer')
        axes[ax_idx].set_ylabel('Logit Value')
        axes[ax_idx].set_title(f'{order_name.capitalize()}\n'
                              f'Final: {logitlens_results[order_name]["final_prediction"]} '
                              f'(Gold: {gold})')
        axes[ax_idx].legend()
        axes[ax_idx].grid(True, alpha=0.3)

    plt.suptitle(f'Logit Lens: Prediction Evolution Through Layers - Test {test_idx}')
    plt.tight_layout()
    plt.savefig(f'logitlens_comparison_test_{test_idx}.png', dpi=150, bbox_inches='tight')
    print(f"[Saved] logitlens_comparison_test_{test_idx}.png")
    plt.close()

# ---------------------- Main Experiment ----------------------

def main():
    print("\n" + "="*80)
    print("STARTING INTERPRETABILITY EXPERIMENTS")
    print("="*80)

    # Run on first few test instances
    num_to_analyze = min(3, len(selected_test_indices))

    for i, test_idx in enumerate(selected_test_indices[:num_to_analyze]):
        test_row = test_row_cache[test_idx]
        labelled_samples = sampled_demos_by_test[test_idx]

        print(f"\n{'#'*80}")
        print(f"ANALYZING TEST INSTANCE {i+1}/{num_to_analyze}")
        print(f"{'#'*80}")

        # Experiment 1: Attention Patterns
        attention_results = analyze_attention_patterns(test_idx, test_row, labelled_samples)
        plot_attention_comparison(attention_results, test_idx)

        # Experiment 2: Logit Lens
        logitlens_results = analyze_logit_lens(test_idx, test_row, labelled_samples)
        plot_logit_lens_comparison(logitlens_results, test_idx)

    print("\n" + "="*80)
    print("EXPERIMENTS COMPLETE")
    print("="*80)

if __name__ == "__main__":
    main()

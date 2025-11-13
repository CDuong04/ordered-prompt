"""
Simplified Interpretability: Attention Patterns & Logit Lens
Comparing sorted_ascending vs sorted_descending orderings

Uses standard transformers library to avoid dependency issues.
"""

import random
from collections import defaultdict
from typing import Dict, List
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from datasets import load_dataset, concatenate_datasets
from transformers import AutoModelForCausalLM, AutoTokenizer

# ---------------------- Config ----------------------
train_file = "data/dbpedia/train_hierarchical.jsonl"
test_file = "data/dbpedia/test_hierarchical.jsonl"
shots_per_label = 3
label_values = (0, 1, 2)
k_examples = shots_per_label * len(label_values)
num_test_instances = 3  # Analyze 3 examples
random_seed = 42

print(f"[CFG] shots={k_examples} tests={num_test_instances}")

# ---------------------- Load model ----------------------
print("[Load] Loading GPT-2 Large")
model_name = "gpt2-large"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    output_attentions=True,  # Enable attention output
    output_hidden_states=True,  # Enable hidden states
)
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
model.eval()
print(f"[Load] Model loaded on device: {device}")
print(f"[Model] Layers: {model.config.n_layer}, Heads: {model.config.n_head}")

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
        with_space = tokenizer.encode(" " + label, add_special_tokens=False)
        no_space = tokenizer.encode(label, add_special_tokens=False)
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

# ---------------------- Demo sampling ----------------------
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

# Define orderings
ascending_order = [0] * shots_per_label + [1] * shots_per_label + [2] * shots_per_label
descending_order = [2] * shots_per_label + [1] * shots_per_label + [0] * shots_per_label

# ---------------------- Analysis Functions ----------------------

@torch.no_grad()
def run_model(prompt_str):
    """Run model and return outputs with attention and hidden states"""
    inputs = tokenizer(prompt_str, return_tensors="pt", truncation=True, max_length=1024).to(device)
    outputs = model(**inputs)
    return inputs, outputs

def get_prediction(logits, token_map):
    """Get prediction from final position logits"""
    last_logits = logits[0, -1, :]
    label_logits = {label: last_logits[token].item() for label, token in token_map.items()}
    prediction = max(label_logits.items(), key=lambda x: x[1])[0]
    return prediction, label_logits

def analyze_attention_patterns(test_idx, test_row, labelled_samples):
    """Analyze attention patterns for ascending vs descending"""
    print(f"\n{'='*80}")
    print(f"Test Instance {test_idx}: {test_row['l1']} -> {test_row['l2']} -> {test_row['l3']}")
    print(f"{'='*80}")

    results = {}

    for order_name, label_sequence in [("ascending", ascending_order), ("descending", descending_order)]:
        ordered_demos = instantiate_order(label_sequence, labelled_samples)
        prompt = format_dbpedia_prompt(test_row, ordered_demos)

        # Run model
        inputs, outputs = run_model(prompt)
        tokens = inputs["input_ids"]

        # Get prediction
        prediction, label_logits = get_prediction(outputs.logits, l3_token_map)
        correct = prediction == test_row["l3"]

        print(f"\n[{order_name.upper()}] Prediction: {prediction} (Gold: {test_row['l3']}) - {'✓' if correct else '✗'}")

        # Extract attention (shape: [n_layers, n_heads, seq_len, seq_len])
        attentions = torch.stack([attn.cpu() for attn in outputs.attentions])  # [n_layers, batch, n_heads, seq_len, seq_len]
        attentions = attentions.squeeze(1)  # Remove batch dimension

        final_pos = tokens.shape[1] - 1
        n_layers = attentions.shape[0]

        # Find demo boundaries (simplified - assume each demo is roughly equal)
        # In practice, you'd want to track exact token positions
        seq_len = tokens.shape[1]
        approx_demo_len = seq_len // (k_examples + 1)  # +1 for test example

        # Aggregate attention by label type
        label_attention_by_layer = np.zeros((n_layers, 3))

        for layer in range(n_layers):
            # Get attention from final token: [n_heads, seq_len]
            final_attn = attentions[layer, :, final_pos, :].mean(dim=0)  # Average across heads

            # Aggregate by demo label type (approximate)
            for demo_idx in range(k_examples):
                label_type = label_sequence[demo_idx]
                demo_start = demo_idx * approx_demo_len
                demo_end = (demo_idx + 1) * approx_demo_len
                label_attention_by_layer[layer, label_type] += final_attn[demo_start:demo_end].mean().item()

        # Normalize
        label_attention_by_layer /= shots_per_label

        results[order_name] = {
            "prediction": prediction,
            "correct": correct,
            "label_logits": label_logits,
            "label_attention_by_layer": label_attention_by_layer,
            "label_sequence": label_sequence,
        }

        print(f"Average attention to label types (across all layers):")
        avg_across_layers = label_attention_by_layer.mean(axis=0)
        for label_type in [0, 1, 2]:
            print(f"  Label {label_type}: {avg_across_layers[label_type]:.4f}")

    return results

def analyze_logit_lens(test_idx, test_row, labelled_samples):
    """Analyze prediction evolution through layers (logit lens)"""
    print(f"\n{'='*80}")
    print(f"LOGIT LENS - Test Instance {test_idx}")
    print(f"{'='*80}")

    results = {}

    for order_name, label_sequence in [("ascending", ascending_order), ("descending", descending_order)]:
        ordered_demos = instantiate_order(label_sequence, labelled_samples)
        prompt = format_dbpedia_prompt(test_row, ordered_demos)

        inputs, outputs = run_model(prompt)
        final_pos = inputs["input_ids"].shape[1] - 1

        # Extract hidden states (tuple of [batch, seq_len, hidden_size])
        hidden_states = outputs.hidden_states  # Includes embedding layer + all transformer layers

        layer_predictions = []
        layer_logits_for_labels = []

        # Start from layer 1 (skip embedding layer at index 0)
        for layer_idx in range(1, len(hidden_states)):
            hidden = hidden_states[layer_idx][0, final_pos, :]  # [hidden_size]

            # Apply final layer norm and projection to vocabulary
            normed = model.transformer.ln_f(hidden)
            layer_logits = model.lm_head(normed)  # [vocab_size]

            # Get logits for our labels
            label_logits = {label: layer_logits[token].item() for label, token in l3_token_map.items()}
            prediction = max(label_logits.items(), key=lambda x: x[1])[0]

            layer_predictions.append(prediction)
            layer_logits_for_labels.append(label_logits)

        final_prediction, final_label_logits = get_prediction(outputs.logits, l3_token_map)

        print(f"\n[{order_name.upper()}] Prediction evolution:")
        print(f"Gold: {test_row['l3']}")

        correct_layers = [i for i, pred in enumerate(layer_predictions) if pred == test_row['l3']]
        if correct_layers:
            print(f"Correct from layer: {correct_layers[0] + 1}")  # +1 because we skip embedding
        else:
            print(f"Never predicts correctly!")

        # Show predictions at key layers
        n_layers = len(layer_predictions)
        key_layers = [0, n_layers // 4, n_layers // 2, 3 * n_layers // 4, n_layers - 1]
        for layer in key_layers:
            if layer < len(layer_predictions):
                pred = layer_predictions[layer]
                marker = "✓" if pred == test_row['l3'] else "✗"
                print(f"  Layer {layer + 1:2d}: {pred} {marker}")

        results[order_name] = {
            "layer_predictions": layer_predictions,
            "layer_logits": layer_logits_for_labels,
            "final_prediction": final_prediction,
            "gold": test_row['l3'],
        }

    return results

# ---------------------- Visualization ----------------------

def plot_attention_comparison(attention_results, test_idx):
    """Plot attention patterns"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax_idx, order_name in enumerate(["ascending", "descending"]):
        data = attention_results[order_name]["label_attention_by_layer"]

        im = axes[ax_idx].imshow(data.T, aspect='auto', cmap='viridis')
        axes[ax_idx].set_xlabel('Layer')
        axes[ax_idx].set_ylabel('Label Type (Affinity)')
        axes[ax_idx].set_yticks([0, 1, 2])
        axes[ax_idx].set_yticklabels(['0 (Different L1)', '1 (Same L1)', '2 (Same L1+L2)'])
        axes[ax_idx].set_title(f'{order_name.capitalize()}\n'
                               f'Pred: {attention_results[order_name]["prediction"]} '
                               f'{"✓" if attention_results[order_name]["correct"] else "✗"}')
        plt.colorbar(im, ax=axes[ax_idx], label='Avg Attention')

    plt.suptitle(f'Attention to Demo Examples by Label Type - Test {test_idx}')
    plt.tight_layout()
    plt.savefig(f'attention_comparison_test_{test_idx}_10shot_large.png', dpi=150, bbox_inches='tight')
    print(f"[Saved] attention_comparison_test_{test_idx}_10shot_large.png")
    plt.close()

def plot_logit_lens_comparison(logitlens_results, test_idx):
    """Plot logit lens"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    gold = logitlens_results["ascending"]["gold"]

    for ax_idx, order_name in enumerate(["ascending", "descending"]):
        layer_logits = logitlens_results[order_name]["layer_logits"]

        # Plot top 3 labels including gold
        all_labels = set()
        for layer_dict in layer_logits:
            all_labels.update(layer_dict.keys())

        labels_to_plot = [gold] + [l for l in sorted(all_labels - {gold},
                                     key=lambda x: sum(ld.get(x, float('-inf')) for ld in layer_logits),
                                     reverse=True)][:2]

        layers = list(range(len(layer_logits)))
        for label in labels_to_plot:
            logit_values = [layer_logits[layer].get(label, float('-inf')) for layer in layers]
            linestyle = '-' if label == gold else '--'
            linewidth = 2.5 if label == gold else 1.5
            axes[ax_idx].plot([l+1 for l in layers], logit_values, label=label,
                            linestyle=linestyle, linewidth=linewidth)

        axes[ax_idx].set_xlabel('Layer')
        axes[ax_idx].set_ylabel('Logit Value')
        axes[ax_idx].set_title(f'{order_name.capitalize()}\n'
                              f'Final: {logitlens_results[order_name]["final_prediction"]} '
                              f'(Gold: {gold})')
        axes[ax_idx].legend()
        axes[ax_idx].grid(True, alpha=0.3)

    plt.suptitle(f'Logit Lens: Prediction Evolution - Test {test_idx}')
    plt.tight_layout()
    plt.savefig(f'logitlens_comparison_test_{test_idx}_10shot_large.png', dpi=150, bbox_inches='tight')
    print(f"[Saved] logitlens_comparison_test_{test_idx}_10shot_large.png")
    plt.close()

# ---------------------- Main ----------------------

def main():
    print("\n" + "="*80)
    print("STARTING INTERPRETABILITY EXPERIMENTS")
    print("="*80)

    for i, test_idx in enumerate(selected_test_indices):
        test_row = test_row_cache[test_idx]
        labelled_samples = sampled_demos_by_test[test_idx]

        print(f"\n{'#'*80}")
        print(f"ANALYZING TEST INSTANCE {i+1}/{len(selected_test_indices)}")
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

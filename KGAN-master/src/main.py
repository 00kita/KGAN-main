import argparse
from data_loader import load_data
from train import train
import numpy as np
import tensorflow as tf


def parse_args():
    parser = argparse.ArgumentParser(description="Run KGAN.")

    # 数据集与模型基本参数
    parser.add_argument('--dataset', nargs='?', default='book', help='Choose a dataset: book or course')
    parser.add_argument('--dim', type=int, default=32, help='Dimension of entity and relation embeddings.')
    parser.add_argument('--n_hop', type=int, default=2, help='Number of hops for aggregation.')
    parser.add_argument('--n_memory', type=int, default=32, help='Number of memories for each hop.')
    parser.add_argument('--kge_weight', type=float, default=0.01, help='Weight of KGE loss.')
    parser.add_argument('--l2_weight', type=float, default=1e-6, help='Weight of L2 loss.')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate.')
    parser.add_argument('--batch_size', type=int, default=1024, help='Batch size.')
    parser.add_argument('--n_epoch', type=int, default=100, help='Number of epochs.')
    parser.add_argument('--n_relations', type=int, default=25, help='(Will be auto-corrected based on dataset)')
    parser.add_argument('--using_all_hops', type=bool, default=True, help='Whether to use all hops for prediction.')
    parser.add_argument('--show_topk', type=bool, default=True, help='Whether to show Top-K metrics.')
    parser.add_argument('--show_loss', type=bool, default=False, help='Whether to print training loss each step.')

    # === 置信度与因果推断参数 ===
    # conf_alpha: 控制语义(Semantic)与门控(Gate)的融合比例
    parser.add_argument('--conf_alpha', type=float, default=0.5, help='Weight of semantic consistency.')

    # ✅ [NEW] causal_lambda: 因果正则化系数 (新增参数)
    parser.add_argument('--causal_lambda', type=float, default=0.0, help='Weight of causal regularization.')

    # 保留旧参数定义以防报错（虽然模型可能不用了）
    parser.add_argument('--conf_lambda', type=float, default=0.0, help='(Deprecated) Old regularization weight.')

    return parser.parse_args()


if __name__ == '__main__':
    # 保持可复现性
    np.random.seed(2020)
    tf.set_random_seed(2020)
    args = parse_args()

    print("=======================================")
    print("📘 Dataset:", args.dataset)
    print("➡️  Loading data...")
    data_info = load_data(args)
    print("✅ Data loaded.")
    # 解包数据
    train_data, test_data, n_entity, n_relation, aggregate_set, relation_set = data_info

    # 🔧 自动检测并修正 n_relations
    args.n_relations = n_relation
    print(f"🔧 Auto-set n_relations = {args.n_relations}")
    print(f"📊 n_entity = {n_entity}, train_size = {len(train_data)}, test_size = {len(test_data)}")

    # 打印关键参数
    print(f"⚙️  Params: LR={args.lr}, Alpha={args.conf_alpha}, Causal_Lambda={args.causal_lambda}")

    print("=======================================")
    print("🚀 Start training KGAN (Causal Enhanced) ...")

    train(args, data_info, args.show_loss)
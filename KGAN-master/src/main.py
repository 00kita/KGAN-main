import argparse
from data_loader import load_data
from train import train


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
    parser.add_argument('--n_epoch', type=int, default=20, help='Number of epochs.')
    parser.add_argument('--n_relations', type=int, default=25, help='(Will be auto-corrected based on dataset)')
    parser.add_argument('--using_all_hops', type=bool, default=True, help='Whether to use all hops for prediction.')
    parser.add_argument('--show_topk', type=bool, default=True, help='Whether to show Top-K metrics.')
    parser.add_argument('--show_loss', type=bool, default=False, help='Whether to print training loss each step.')

    return parser.parse_args()


if __name__ == '__main__':
    # 保持可复现性
    import numpy as np
    import tensorflow as tf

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

    print("=======================================")
    print("🚀 Start training KGAN ...")

    train(args, data_info, args.show_loss)

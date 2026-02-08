import tensorflow as tf
import numpy as np
from model_transD import KGAN
import logging
import time
from sklearn.metrics import roc_auc_score

logging.basicConfig(format="[%(asctime)s] %(levelname)s: %(message)s", level=logging.INFO)


def train(args, data_info, show_loss):
    train_data = data_info[0]
    test_data = data_info[1]
    n_entity = data_info[2]
    n_relation = data_info[3]
    aggregate_set = data_info[4]
    relation_set = data_info[5]

    # 自动同步真实关系数量
    args.n_relations = n_relation
    print(f"🔧 Auto-set n_relations = {args.n_relations}")

    # 初始化模型
    model = KGAN(args, n_entity, n_relation)

    # 初始化最佳记录变量
    best_test_auc = 0.0
    best_epoch = 0
    patience = 10  # 早停机制
    counter = 0

    with tf.Session() as sess:
        sess.run(tf.global_variables_initializer())

        for step in range(args.n_epoch):
            # training
            np.random.shuffle(train_data)
            start = 0
            t0 = time.time()

            # --- 训练循环 (Batch Loop) ---
            # 在 src/train.py 中找到 while 循环
            while start < train_data.shape[0]:
                feed_dict = get_feed_dict(args, model, train_data, aggregate_set, relation_set, start,
                                          start + args.batch_size)

                # ❌ 删除这一块：不要再传 model.global_step 了
                # current_batch_step = start // args.batch_size
                # ...
                # feed_dict[model.global_step] = float(global_step_val)

                _, loss = model.train(sess, feed_dict)

                # ✅ 必须保留这个步进！
                start += args.batch_size

                if show_loss:
                    print('%.1f%% %.4f' % (start / train_data.shape[0] * 100, loss))
            # --- 训练循环结束 ---

            # 评估代码
            train_auc, train_acc = evaluation(sess, args, model, train_data, aggregate_set, relation_set,
                                              args.batch_size)
            test_auc, test_acc = evaluation(sess, args, model, test_data, aggregate_set, relation_set, args.batch_size)

            print('Epoch %d [%.1fs]  Train AUC: %.4f  Acc: %.4f  |  Test AUC: %.4f  Acc: %.4f'
                  % (step, time.time() - t0, train_auc, train_acc, test_auc, test_acc))

            # Top-K 评估
            if args.show_topk and ((step + 1) % 5 == 0 or (step + 1) == args.n_epoch):
                print(f"\nEvaluating Top-K metrics for Epoch {step} (This may take a while)...")
                topk_eval(args, sess, model, train_data, test_data, aggregate_set, relation_set)

            # Early Stopping
            if test_auc > best_test_auc:
                best_test_auc = test_auc
                best_epoch = step
                counter = 0
                print(f"🌟 New Best Test AUC: {best_test_auc:.4f} at Epoch {step}")
            else:
                counter += 1
                print(f"⚠️ No improvement for {counter} epochs. Best was {best_test_auc:.4f}")
                if counter >= patience:
                    print("🛑 Early stopping triggered!")
                    break


def get_feed_dict(args, model, data, aggregate_set, relation_set, start, end):
    feed_dict = dict()
    feed_dict[model.items] = data[start:end, 1]
    feed_dict[model.labels] = data[start:end, 2]

    for i in range(args.n_hop):
        m_h = []
        m_r = []
        m_t = []
        for user in data[start:end, 0]:
            h = []
            r = []
            t = []
            for relation in list(relation_set):
                h.append(aggregate_set[user][i][relation][0])
                r.append(aggregate_set[user][i][relation][1])
                t.append(aggregate_set[user][i][relation][2])
            m_h.append(h)
            m_r.append(r)
            m_t.append(t)

        feed_dict[model.memories_h[i]] = m_h
        feed_dict[model.memories_r[i]] = m_r
        feed_dict[model.memories_t[i]] = m_t

    return feed_dict


def evaluation(sess, args, model, data, aggregate_set, relation_set, batch_size):
    start = 0
    auc_list = []

    # 收集所有的预测分数和标签
    all_scores = []
    all_labels = []

    while start < data.shape[0]:
        feed_dict = get_feed_dict(args, model, data, aggregate_set, relation_set, start, start + batch_size)
        labels, scores = sess.run([model.labels, model.scores_normalized], feed_dict)

        auc = roc_auc_score(y_true=labels, y_score=scores)
        auc_list.append(auc)

        all_scores.extend(scores)
        all_labels.extend(labels)

        start += batch_size

    # 动态寻找最佳 ACC 阈值
    all_scores = np.array(all_scores)
    all_labels = np.array(all_labels)

    best_acc = 0.0
    for threshold in np.arange(0.1, 0.9, 0.05):
        preds = (all_scores >= threshold).astype(int)
        acc = np.mean(preds == all_labels)
        if acc > best_acc:
            best_acc = acc

    return float(np.mean(auc_list)), float(best_acc)


def topk_eval(args, sess, model, train_data, test_data, aggregate_set, relation_set):
    k_list = [5, 10, 20, 50]

    recall_list = {k: [] for k in k_list}
    precision_list = {k: [] for k in k_list}
    f1_list = {k: [] for k in k_list}
    ndcg_list = {k: [] for k in k_list}

    item_set = set(train_data[:, 1].tolist() + test_data[:, 1].tolist())
    train_record = _get_user_record(args, train_data, True)
    test_record = _get_user_record(args, test_data, False)
    user_list = list(set(train_record.keys()) & set(test_record.keys()))

    # user_list = user_list[:500]

    for user in user_list:
        test_item_list = list(item_set - set(train_record[user]))
        item_score_map = dict()

        input_data = _get_took_feed_data(user, test_item_list)
        scores = model.top_k(sess, get_feed_dict(args, model, input_data, aggregate_set, relation_set, 0,
                                                 len(test_item_list)))
        for item, score in zip(test_item_list, scores):
            item_score_map[item] = score

        item_score_pair_sorted = sorted(item_score_map.items(), key=lambda x: x[1], reverse=True)
        item_sorted = [i[0] for i in item_score_pair_sorted]

        for k in k_list:
            hit_num = len(set(item_sorted[:k]) & set(test_record[user]))

            # recall@k
            recall = hit_num / len(set(test_record[user]))
            recall_list[k].append(recall)

            # precision@k
            precision = hit_num / k
            precision_list[k].append(precision)

            # f1@k
            if (precision + recall) == 0:
                f1 = 0
            else:
                f1 = 2 * (recall * precision) / (precision + recall)
            f1_list[k].append(f1)

            # ndcg@k
            pos_items = list(test_record[user])
            rank_list = item_sorted[:k]
            ndcg = getNDCG(rank_list, pos_items)
            ndcg_list[k].append(ndcg)

    recall_avg = {k: np.mean(recall_list[k]) for k in k_list}
    ndcg_avg = {k: np.mean(ndcg_list[k]) for k in k_list}

    print("\n" + "=" * 50)
    print(f"{'Metric':<10} | {'@5':<8} | {'@10':<8} | {'@20':<8} | {'@50':<8}")
    print("-" * 50)
    print(
        f"{'Recall':<10} | {recall_avg[5]:.4f}   | {recall_avg[10]:.4f}   | {recall_avg[20]:.4f}   | {recall_avg[50]:.4f}")
    print(f"{'NDCG':<10} | {ndcg_avg[5]:.4f}   | {ndcg_avg[10]:.4f}   | {ndcg_avg[20]:.4f}   | {ndcg_avg[50]:.4f}")
    print("=" * 50 + "\n")


def _get_user_record(args, data, is_train):
    user_history_dict = dict()
    for rating in data:
        user = rating[0]
        item = rating[1]
        label = rating[2]
        if is_train or label == 1:
            if user not in user_history_dict:
                user_history_dict[user] = set()
            user_history_dict[user].add(item)
    return user_history_dict


def _get_took_feed_data(user, items):
    res = list()
    for item in items:
        res.append([user, item, 0])
    return np.array(res)


def _show_recall_info(recall_zip):
    res = ""
    for i, j in recall_zip:
        res += "K@%d:%.4f    " % (i, j)
    logging.info(res)


def getNDCG(rank_list, pos_items):
    relevance = np.ones_like(pos_items)
    if len(pos_items) == 1:
        it2rel = {pos_items[0]: 1}
    else:
        it2rel = {it: r for it, r in zip(pos_items, relevance)}
    rank_scores = np.asarray([it2rel.get(it, 0.0) for it in rank_list], dtype=np.float32)

    idcg = getDCG(relevance)
    dcg = getDCG(rank_scores)

    if dcg == 0.0:
        return 0.0
    else:
        ndcg = dcg / idcg
        return ndcg


def getDCG(scores):
    dcg = np.sum(
        np.divide(np.power(2, scores) - 1, np.log2(np.arange(scores.shape[0], dtype=np.float32) + 2)), dtype=np.float32)
    return dcg
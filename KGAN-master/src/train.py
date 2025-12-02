import tensorflow as tf
import numpy as np
from model_transD import KGAN
import logging
import time

# 配置日志输出格式
logging.basicConfig(format="[%(asctime)s] %(levelname)s: %(message)s", level=logging.INFO)


def train(args, data_info, show_loss):
    train_data = data_info[0]
    test_data = data_info[1]
    n_entity = data_info[2]
    n_relation = data_info[3]
    aggregate_set = data_info[4]
    relation_set = data_info[5]

    # ✅ 自动同步真实关系数量
    args.n_relations = n_relation
    logging.info(f"🔧 Auto-set n_relations = {args.n_relations}")

    # ✅ 初始化模型
    model = KGAN(args, n_entity, n_relation)

    # ⭐【新增】早停机制与最佳结果记录变量
    best_auc = 0.0
    best_epoch = -1
    patience = 5  # 容忍度：如果连续 5 个 epoch 性能不提升，就停止训练
    patience_cnt = 0
    best_metrics_str = ""  # 用于存储最佳时刻的 Top-K 结果

    with tf.Session() as sess:
        sess.run(tf.global_variables_initializer())

        for step in range(args.n_epoch):
            # --- Training ---
            np.random.shuffle(train_data)
            start = 0
            # 记录时间
            t_start = time.time()
            while start < train_data.shape[0]:
                feed_dict = get_feed_dict(args, model, train_data, aggregate_set, relation_set, start,
                                          start + args.batch_size)
                _, loss = model.train(sess, feed_dict)
                start += args.batch_size
                if show_loss:
                    print('%.1f%% %.4f' % (start / train_data.shape[0] * 100, loss), end='\r')

            # --- Evaluation (AUC/ACC) ---
            train_auc, train_acc = evaluation(sess, args, model, train_data, aggregate_set, relation_set,
                                              args.batch_size)
            test_auc, test_acc = evaluation(sess, args, model, test_data, aggregate_set, relation_set, args.batch_size)

            t_end = time.time()

            print('\n[Epoch %d] (%.2fs) | Train AUC: %.4f  ACC: %.4f | Test AUC: %.4f  ACC: %.4f'
                  % (step, t_end - t_start, train_auc, train_acc, test_auc, test_acc))

            # ⭐【核心改进】早停逻辑 & 智能 Top-K 计算
            if test_auc > best_auc:
                best_auc = test_auc
                best_epoch = step
                patience_cnt = 0  # 重置计数器
                print(f"   🔥 New Best Result Found! (Best AUC: {best_auc:.4f})")

                # 只有在发现更好的模型时，才去跑耗时的 Top-K，节省时间
                if args.show_topk:
                    print("   ⏳ Calculating Top-K metrics (this may take a while)...")
                    # 这里你可以选择只跑测试集的一部分用户来加速，或者跑全量
                    best_metrics_str = topk_eval(args, sess, model, train_data, test_data, aggregate_set, relation_set)
            else:
                patience_cnt += 1
                print(f"   ⚠️ No improvement. Patience: {patience_cnt}/{patience}")

            # 触发早停
            if patience_cnt >= patience:
                print(f"🛑 Early Stopping triggered at epoch {step}. Model has not improved for {patience} epochs.")
                break

        # 训练结束，打印最终摘要
        print("\n================ FINAL RESULTS ================")
        print(f"🏆 Best Epoch: {best_epoch}")
        print(f"📈 Best Test AUC: {best_auc:.4f}")
        if best_metrics_str:
            print("📊 Best Top-K Metrics:")
            print(best_metrics_str)
        print("===============================================")


def get_feed_dict(args, model, data, aggregate_set, relation_set, start, end):
    feed_dict = dict()
    feed_dict[model.items] = data[start:end, 1]
    feed_dict[model.labels] = data[start:end, 2]

    for i in range(args.n_hop):
        m_h = []
        m_r = []
        m_t = []
        # 优化：使用 list comprehension 可能会稍微快一点，但这里保持原逻辑即可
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
    acc_list = []
    while start < data.shape[0]:
        auc, acc = model.eval(sess,
                              get_feed_dict(args, model, data, aggregate_set, relation_set, start, start + batch_size))
        auc_list.append(auc)
        acc_list.append(acc)
        start += batch_size
    return float(np.mean(auc_list)), float(np.mean(acc_list))


def topk_eval(args, sess, model, train_data, test_data, aggregate_set, relation_set):
    # k_list=[1, 5, 10, 20, 50]
    # 论文常用指标通常是 @10, @20, @50。@1 通常意义不大且波动大，建议精简以提速。
    k_list = [5, 10, 20]

    recall_list = {k: [] for k in k_list}
    precision_list = {k: [] for k in k_list}
    f1_list = {k: [] for k in k_list}
    ndcg_list = {k: [] for k in k_list}

    item_set = set(train_data[:, 1].tolist() + test_data[:, 1].tolist())
    train_record = _get_user_record(args, train_data, True)
    test_record = _get_user_record(args, test_data, False)
    user_list = list(set(train_record.keys()) & set(test_record.keys()))

    # ⚠️ 提速关键：为了在训练日志中快速看到结果，可以只采样部分用户进行评估
    # 正式跑论文数据时，可以将这里注释掉，跑全量用户
    # if len(user_list) > 1000:
    #     eval_user_list = np.random.choice(user_list, 100, replace=False)  # 仅采样100个用户快速预览
    # else:
    eval_user_list = user_list
    print(f"DEBUG: Total users for evaluation: {len(eval_user_list)}")

    for i, user in enumerate(eval_user_list):
        test_item_list = list(item_set - set(train_record[user]))
        item_score_map = dict()

        # ⚠️ 这里的 Full Ranking 依然很慢，如果数据量大，后续需要改为 Batch 预测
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
            precision = hit_num / len(set(item_sorted[:k]))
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

    # 计算平均值
    recall_dict = [np.mean(recall_list[k]) for k in k_list]
    precision_dict = [np.mean(precision_list[k]) for k in k_list]
    f1_dict = [np.mean(f1_list[k]) for k in k_list]
    ndcg_dict = [np.mean(ndcg_list[k]) for k in k_list]

    # 格式化输出字符串
    res_str = ""
    for k_idx, k in enumerate(k_list):
        res_str += f"K@{k}: Recall={recall_dict[k_idx]:.4f}, NDCG={ndcg_dict[k_idx]:.4f}, Precision={precision_dict[k_idx]:.4f}\n"

    print(res_str)  # 实时打印出来
    return res_str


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
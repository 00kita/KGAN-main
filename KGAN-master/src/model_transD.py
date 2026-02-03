import tensorflow as tf
import numpy as np
from sklearn.metrics import roc_auc_score

# 尝试适配不同版本的 Keras 导入
try:
    from tensorflow.keras.layers import Dense, Dropout
except ImportError:
    from keras.layers import Dense, Dropout


class KGAN(object):
    def __init__(self, args, n_entity, n_relation):
        self._parse_args(args, n_entity, n_relation)
        self._build_inputs()
        self._build_embeddings()
        self._build_model(args)
        self._build_loss()
        self._build_train()

    def _parse_args(self, args, n_entity, n_relation):
        self.n_entity = n_entity
        self.n_relation = n_relation
        self.dim = args.dim
        self.n_hop = args.n_hop
        self.n_relations = n_relation
        self.kge_weight = args.kge_weight
        self.l2_weight = args.l2_weight
        self.lr = args.lr
        self.n_memory = args.n_memory
        self.using_all_hops = args.using_all_hops

        # === 置信度超参数 ===
        # 建议设为 0.5，让神经网络和语义一致性平等贡献
        self.conf_alpha = getattr(args, 'conf_alpha', 0.5)

    def _build_inputs(self):
        self.items = tf.placeholder(dtype=tf.int32, shape=[None], name="items")
        self.labels = tf.placeholder(dtype=tf.float32, shape=[None], name="labels")
        # 移除 global_step，回归简单稳定

        self.memories_h = []
        self.memories_r = []
        self.memories_t = []

        for hop in range(self.n_hop):
            self.memories_h.append(
                tf.placeholder(dtype=tf.int32, shape=[None, self.n_relations, self.n_memory],
                               name=f"memories_h_{hop}")
            )
            self.memories_r.append(
                tf.placeholder(dtype=tf.int32, shape=[None, self.n_relations, self.n_memory],
                               name=f"memories_r_{hop}")
            )
            self.memories_t.append(
                tf.placeholder(dtype=tf.int32, shape=[None, self.n_relations, self.n_memory],
                               name=f"memories_t_{hop}")
            )

    def _build_embeddings(self):
        self.entity_emb_matrix = tf.get_variable(
            name="entity_emb_matrix", dtype=tf.float32,
            shape=[self.n_entity, self.dim],
            initializer=tf.contrib.layers.xavier_initializer()
        )
        last_entity_init = tf.get_variable(
            name="last_entity", dtype=tf.float32,
            shape=[1, self.dim],
            initializer=tf.zeros_initializer()
        )
        self.entity_emb_matrix = tf.concat([self.entity_emb_matrix, last_entity_init], 0)

        self.relation_emb_matrix = tf.get_variable(
            name="relation_emb_matrix", dtype=tf.float32,
            shape=[self.n_relation, self.dim],
            initializer=tf.contrib.layers.xavier_initializer()
        )

        self.ent_transfer = tf.get_variable(
            name="ent_transfer", dtype=tf.float32,
            shape=[self.n_entity, self.dim],
            initializer=tf.contrib.layers.xavier_initializer()
        )
        self.ent_transfer = tf.concat([self.ent_transfer, last_entity_init], 0)

        self.rel_transfer = tf.get_variable(
            name="rel_transfer", dtype=tf.float32,
            shape=[self.n_relation, self.dim],
            initializer=tf.contrib.layers.xavier_initializer()
        )

    def _build_model(self, args):
        self.transform_matrix = tf.get_variable(
            name="transform_matrix", shape=[self.dim, self.dim], dtype=tf.float32,
            initializer=tf.contrib.layers.xavier_initializer()
        )

        self.item_embeddings = tf.nn.embedding_lookup(self.entity_emb_matrix, self.items)

        self.h_emb_list, self.r_emb_list, self.t_emb_list = [], [], []
        self.h_t_emb_list, self.r_t_emb_list, self.t_t_emb_list = [], [], []
        self.h_transfer_list, self.t_transfer_list = [], []

        for i in range(self.n_hop):
            memories_h = tf.reshape(self.memories_h[i], shape=[-1, args.n_memory])
            memories_r = tf.reshape(self.memories_r[i], shape=[-1, args.n_memory])
            memories_t = tf.reshape(self.memories_t[i], shape=[-1, args.n_memory])

            self.h_emb_list.append(tf.nn.embedding_lookup(self.entity_emb_matrix, memories_h))
            self.r_emb_list.append(tf.nn.embedding_lookup(self.relation_emb_matrix, memories_r))
            self.t_emb_list.append(tf.nn.embedding_lookup(self.entity_emb_matrix, memories_t))

            self.h_t_emb_list.append(tf.nn.embedding_lookup(self.ent_transfer, memories_h))
            self.r_t_emb_list.append(tf.nn.embedding_lookup(self.rel_transfer, memories_r))
            self.t_t_emb_list.append(tf.nn.embedding_lookup(self.ent_transfer, memories_t))

        for hop in range(self.n_hop):
            self.h_transfer_list.append(self._calc(self.h_emb_list[hop],
                                                   self.h_t_emb_list[hop],
                                                   self.r_t_emb_list[hop]))
            self.t_transfer_list.append(self._calc(self.t_emb_list[hop],
                                                   self.t_t_emb_list[hop],
                                                   self.r_t_emb_list[hop]))

        o_list = self.intra_inter_group_attention(args)

        self.user_embeddings = o_list[-1]
        if self.using_all_hops:
            for i in range(self.n_hop - 1):
                self.user_embeddings += o_list[i]

        # 1. 计算置信度
        self._build_confidence(self.user_embeddings, self.item_embeddings)

        # 2. 计算原始 KGAN 分数 (Logits)
        self.scores = tf.squeeze(self.predict(self.item_embeddings, o_list))

        # 3. ✅【核心修正】概率融合
        # Final_Prob = Sigmoid(KGAN_Score) * Confidence
        # 如果 Confidence 低，最终概率就被压低，这才是正确的“过滤”方式
        self.scores_normalized = tf.sigmoid(self.scores) * self.confidence

    def _build_confidence(self, user_emb, item_emb):
        # 语义一致性
        u_norm = tf.nn.l2_normalize(user_emb, axis=1)
        i_norm = tf.nn.l2_normalize(item_emb, axis=1)
        cosine_sim = tf.reduce_sum(tf.multiply(u_norm, i_norm), axis=1)
        self.p_semantic = (cosine_sim + 1.0) / 2.0

        # 门控机制
        concat_input = tf.concat([user_emb, item_emb], axis=1)
        hidden_gate = Dense(
            units=32, activation='relu', name='gate_hidden',
            kernel_regularizer=tf.contrib.layers.l2_regularizer(self.l2_weight)
        )(concat_input)
        gate_logit = Dense(
            units=1, activation=None, name='gate_output',
            kernel_regularizer=tf.contrib.layers.l2_regularizer(self.l2_weight)
        )(hidden_gate)
        self.p_gate = tf.squeeze(tf.sigmoid(gate_logit))

        # 简单的线性融合，固定 Alpha，不搞花哨的动态衰减
        raw_confidence = self.conf_alpha * self.p_semantic + (1.0 - self.conf_alpha) * self.p_gate
        self.confidence = tf.maximum(raw_confidence, 0.01)  # 保持一个极小值防止全0

    def _calc(self, h, t, r):
        ht = tf.reduce_sum(h * t, axis=2, keepdims=True)
        transfer_emd = h + ht * r
        return transfer_emd

    def intra_inter_group_attention(self, args):
        o_list = []
        for hop in range(self.n_hop):
            Rh = tf.concat([self.h_transfer_list[hop], self.r_emb_list[hop]], axis=2)
            Rh = Dense(units=args.dim, activation=None, name=f'aggregate_Rh_{hop}',
                       kernel_regularizer=tf.contrib.layers.l2_regularizer(args.l2_weight))(Rh)
            Rh = Dropout(0.5)(Rh)
            Rh = tf.nn.relu(Rh)

            Rh = tf.reshape(Rh, shape=[-1, self.n_relations, args.n_memory, args.dim])

            v = tf.expand_dims(self.item_embeddings, axis=1)
            v = tf.expand_dims(v, axis=-1)
            probs = tf.squeeze(tf.matmul(Rh, v), axis=3)
            probs = tf.reshape(probs, shape=[-1, args.n_memory])
            probs_normalized = tf.nn.softmax(probs)
            probs_expanded = tf.expand_dims(probs_normalized, axis=2)
            o = tf.reduce_sum(self.t_transfer_list[hop] * probs_expanded, axis=1)
            o = tf.reshape(o, shape=[-1, self.n_relations, args.dim])

            attention = Dense(units=args.dim, activation=None, name=f'aggregate_relation_{hop}',
                              kernel_regularizer=tf.contrib.layers.l2_regularizer(args.l2_weight))(o)
            attention = Dropout(0.5)(attention)
            attention = tf.nn.relu(attention)
            attention = Dense(units=1, activation='relu', name=f'activate_dense_{hop}', use_bias=False,
                              kernel_regularizer=tf.contrib.layers.l2_regularizer(args.l2_weight))(attention)
            attention = tf.squeeze(attention, axis=2)
            attention_weight_norm = tf.nn.softmax(attention, axis=-1)
            attention_weight_expand = tf.expand_dims(attention_weight_norm, axis=-1)
            o = tf.reduce_sum(o * attention_weight_expand, axis=1)
            self.item_embeddings = self.update_item_embedding(self.item_embeddings, o)
            o_list.append(o)
        return o_list

    def update_item_embedding(self, item_embeddings, o):
        return tf.matmul(item_embeddings + o, self.transform_matrix)

    def predict(self, item_embeddings, o_list):
        y = o_list[-1]
        if self.using_all_hops:
            for i in range(self.n_hop - 1):
                y += o_list[i]
        return tf.reduce_sum(item_embeddings * y, axis=1)

    def _build_loss(self):
        # ✅【核心修正】手动计算 Cross Entropy
        # 因为我们的 scores_normalized 是 (Sigmoid * Conf)，不再是标准的 Logits，不能用 tf.nn.sigmoid_cross_entropy

        epsilon = 1e-9
        # y * -log(p) + (1-y) * -log(1-p)
        p = tf.clip_by_value(self.scores_normalized, epsilon, 1.0 - epsilon)

        loss_term = - (self.labels * tf.log(p) + (1.0 - self.labels) * tf.log(1.0 - p))
        self.base_loss = tf.reduce_mean(loss_term)

        # KGE Loss (保持不变)
        self.kge_loss = 0
        for hop in range(self.n_hop):
            hR = tf.concat([self.h_transfer_list[hop], self.r_emb_list[hop]], axis=2)
            hR = Dense(units=self.dim, activation='relu', name=f'hR_dense_{hop}', use_bias=False,
                       kernel_regularizer=tf.contrib.layers.l2_regularizer(self.l2_weight))(hR)
            hR = Dropout(0.5)(hR)
            hR_expanded = tf.expand_dims(hR, axis=3)
            t_transfer_expanded = tf.expand_dims(self.t_transfer_list[hop], axis=2)
            hRt = tf.squeeze(tf.matmul(hR_expanded, t_transfer_expanded))
            self.kge_loss += tf.reduce_mean(tf.sigmoid(hRt))
        self.kge_loss = -self.kge_weight * self.kge_loss

        self.l2_loss = 0
        for hop in range(self.n_hop):
            self.l2_loss += tf.reduce_mean(tf.reduce_sum(self.h_transfer_list[hop] ** 2))
            self.l2_loss += tf.reduce_mean(tf.reduce_sum(self.t_transfer_list[hop] ** 2))
            self.l2_loss += tf.reduce_mean(tf.reduce_sum(self.r_emb_list[hop] ** 2))
            self.l2_loss += tf.nn.l2_loss(self.transform_matrix)
        self.l2_loss = self.l2_weight * self.l2_loss

        self.loss = self.base_loss + self.kge_loss + self.l2_loss

    def _build_train(self):
        # 梯度裁剪 (保持，这是好东西)
        optimizer = tf.train.AdamOptimizer(self.lr)
        grads_and_vars = optimizer.compute_gradients(self.loss)
        clipped_grads = [(tf.clip_by_norm(grad, 5.0), var) for grad, var in grads_and_vars if grad is not None]
        self.optimizer = optimizer.apply_gradients(clipped_grads)

    def train(self, sess, feed_dict):
        return sess.run([self.optimizer, self.loss], feed_dict)

    def eval(self, sess, feed_dict):
        labels, scores = sess.run([self.labels, self.scores_normalized], feed_dict)
        auc = roc_auc_score(y_true=labels, y_score=scores)
        predictions = [1 if i >= 0.5 else 0 for i in scores]
        acc = np.mean(np.equal(predictions, labels))
        return auc, acc

    def top_k(self, sess, feed_dict):
        scores = sess.run(self.scores_normalized, feed_dict)
        return scores
import tensorflow as tf
import numpy as np
from keras.layers import Dense, Dropout
from sklearn.metrics import roc_auc_score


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

    def _build_inputs(self):
        self.items = tf.placeholder(dtype=tf.int32, shape=[None], name="items")
        self.labels = tf.placeholder(dtype=tf.float32, shape=[None], name="labels")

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
        self.oR_matrix = tf.get_variable(
            name="oR_matrix", shape=[self.dim, self.dim], dtype=tf.float32,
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

        # 获取聚合后的用户表示 (o_list)
        o_list = self.intra_inter_group_attention(args)

        self.scores = tf.squeeze(self.predict(self.item_embeddings, o_list))
        self.scores_normalized = tf.sigmoid(self.scores)

    def _calc(self, h, t, r):
        ht = tf.reduce_sum(h * t, axis=2, keepdims=True)
        transfer_emd = h + ht * r
        return transfer_emd

    # ==================================================================================
    # 🌟 创新点 1: Multi-Head Knowledge Attention
    # ==================================================================================
    def intra_inter_group_attention(self, args):
        o_list = []
        n_heads = 2
        head_dim = args.dim // n_heads
        if args.dim % n_heads != 0:
            n_heads = 1;
            head_dim = args.dim

        for hop in range(self.n_hop):
            Rh = tf.concat([self.h_transfer_list[hop], self.r_emb_list[hop]], axis=2)

            Rh_proj = Dense(
                units=args.dim,
                activation='relu',
                name=f'Rh_proj_{hop}',
                kernel_regularizer=tf.contrib.layers.l2_regularizer(args.l2_weight)
            )(Rh)

            # ✅【微调 1】Lower Dropout (0.5 -> 0.2)
            # 防止丢失过多信息，让模型学得更扎实
            Rh_proj = Dropout(0.2)(Rh_proj)

            Rh_split = tf.reshape(Rh_proj, shape=[-1, self.n_relations, args.n_memory, n_heads, head_dim])

            v = tf.expand_dims(self.item_embeddings, axis=1)
            v = tf.expand_dims(v, axis=-1)
            v = tf.reshape(v, shape=[-1, 1, 1, n_heads, head_dim])

            scores = tf.reduce_sum(Rh_split * v, axis=-1)
            scores = scores / tf.sqrt(tf.cast(head_dim, tf.float32))
            scores = tf.nn.softmax(scores, axis=2)

            # ✅【微调 2】Lower Attention Dropout (0.2 -> 0.1)
            scores = Dropout(0.1)(scores)

            t_val = tf.reshape(self.t_transfer_list[hop],
                               shape=[-1, self.n_relations, args.n_memory, n_heads, head_dim])
            scores_expanded = tf.expand_dims(scores, axis=-1)
            o_heads = tf.reduce_sum(t_val * scores_expanded, axis=2)

            o = tf.reshape(o_heads, shape=[-1, self.n_relations, args.dim])
            o = Dense(
                units=args.dim,
                activation=None,
                name=f'o_proj_{hop}',
                kernel_regularizer=tf.contrib.layers.l2_regularizer(args.l2_weight)
            )(o)

            attention = Dense(units=args.dim, activation='tanh', name=f'aggregate_relation_{hop}',
                              kernel_regularizer=tf.contrib.layers.l2_regularizer(args.l2_weight))(o)
            attention = Dense(units=1, activation=None, name=f'activate_dense_{hop}', use_bias=False,
                              kernel_regularizer=tf.contrib.layers.l2_regularizer(args.l2_weight))(attention)
            attention_weight = tf.nn.softmax(attention, axis=1)

            o = tf.reduce_sum(o * attention_weight, axis=1)

            self.item_embeddings = self.update_item_embedding(self.item_embeddings, o)
            o_list.append(o)

        return o_list

    # ==================================================================================
    # 🌟 创新点 2: Adaptive Knowledge Gating
    # ==================================================================================
    def update_item_embedding(self, item_embeddings, o):
        concat_input = tf.concat([item_embeddings, o], axis=-1)

        z = Dense(
            units=self.dim,
            activation='sigmoid',
            name='fusion_gate',
            bias_initializer=tf.zeros_initializer()
        )(concat_input)

        o_trans = Dense(units=self.dim, activation='tanh', name='neighbor_trans')(o)

        # ✅【微调 3】Lower Gate Dropout (0.3 -> 0.1)
        o_trans = Dropout(0.1)(o_trans)

        updated_embeddings = tf.multiply(z, item_embeddings) + tf.multiply(1.0 - z, o_trans)
        return tf.matmul(updated_embeddings, self.transform_matrix)

    # ==================================================================================
    # 🌟 创新点 3: Multi-Scale Contrastive Learning (多尺度对比学习)
    # ==================================================================================
    def _create_ssl_loss(self, ssl_temp=0.1):
        # 这是一个 Top-Tier 的改进：不仅仅是一次对比，而是多尺度对比
        # 这样模型既能学到微小扰动的不变性，也能学到稍大扰动的不变性

        def compute_ssl_for_noise(stddev):
            noise1 = tf.random_normal(shape=tf.shape(self.item_embeddings), stddev=stddev)
            noise2 = tf.random_normal(shape=tf.shape(self.item_embeddings), stddev=stddev)

            view1 = tf.nn.l2_normalize(self.item_embeddings + noise1, axis=1)
            view2 = tf.nn.l2_normalize(self.item_embeddings + noise2, axis=1)

            pos = tf.reduce_sum(view1 * view2, axis=1)
            pos = tf.exp(pos / ssl_temp)

            ttl = tf.matmul(view1, view2, transpose_b=True)
            ttl = tf.reduce_sum(tf.exp(ttl / ssl_temp), axis=1)

            return -tf.reduce_mean(tf.log(pos / ttl))

        # 融合两个尺度的 Loss
        loss_small = compute_ssl_for_noise(0.01)  # 微扰
        loss_large = compute_ssl_for_noise(0.03)  # 强扰

        return 0.5 * loss_small + 0.5 * loss_large

    def predict(self, item_embeddings, o_list):
        y = o_list[-1]
        if self.using_all_hops:
            for i in range(self.n_hop - 1):
                y += o_list[i]
        return tf.reduce_sum(item_embeddings * y, axis=1)

    def _build_loss(self):
        # 回归标准的 Loss
        self.base_loss = tf.reduce_mean(
            tf.nn.sigmoid_cross_entropy_with_logits(labels=self.labels, logits=self.scores))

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

        # 权重设为 0.05
        self.ssl_weight = 0.05
        self.ssl_loss = self._create_ssl_loss(ssl_temp=0.1)

        self.loss = self.base_loss + self.kge_loss + self.l2_loss + self.ssl_weight * self.ssl_loss

    def _build_train(self):
        self.global_step = tf.Variable(0, trainable=False, name='global_step')
        decay_steps = 100
        decay_rate = 0.96

        learning_rate = tf.train.exponential_decay(
            self.lr, self.global_step, decay_steps, decay_rate, staircase=True
        )

        self.optimizer = tf.train.AdamOptimizer(learning_rate).minimize(
            self.loss, global_step=self.global_step
        )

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
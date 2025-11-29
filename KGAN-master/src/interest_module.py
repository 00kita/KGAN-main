import tensorflow as tf

class InterestModule(object):
    def __init__(self, top_k=6):
        self.top_k = top_k

    def compute_similarity(self, user_emb, all_user_emb):
        """
        user_emb: shape [dim]
        all_user_emb: shape [n_users, dim]
        return cosine similarity [n_users]
        """
        user_norm = tf.nn.l2_normalize(user_emb, axis=-1)
        all_norm = tf.nn.l2_normalize(all_user_emb, axis=-1)
        sim = tf.reduce_sum(user_norm * all_norm, axis=-1)   # shape [n_users]
        return sim

    def get_interest_weight(self, user_emb, all_user_emb, user_course_matrix):
        """
        user_emb: shape [dim]
        all_user_emb: [n_users, dim]
        user_course_matrix: [n_users, n_items], 0/1
        return: interest score over courses: shape [n_items]
        """

        # ---- 1. 计算与所有用户的相似度 ----
        sim = self.compute_similarity(user_emb, all_user_emb)  # [n_users]

        # ---- 2. 取 top-k 相似用户 ----
        top_k_values, top_k_idx = tf.nn.top_k(sim, k=self.top_k)   # shape [top_k]

        # ---- 3. 相似用户对每个课程的选择概率 ----
        # 取得 top-k 用户的选课矩阵
        top_k_courses = tf.gather(user_course_matrix, top_k_idx)  # [top_k, n_items]

        # ---- 4. 计算课程兴趣权重（相似度加权平均） ----
        sim_expanded = tf.expand_dims(top_k_values, axis=1)  # [top_k, 1]
        weighted_choice = tf.reduce_sum(sim_expanded * tf.cast(top_k_courses, tf.float32), axis=0)

        # 归一化
        interest_score = weighted_choice / (tf.reduce_sum(top_k_values) + 1e-8)

        return interest_score  # shape [n_items]

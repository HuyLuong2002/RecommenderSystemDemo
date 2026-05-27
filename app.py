import os
import subprocess
import sys
import time
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import csr_matrix

from movielens_loader import load_movielens_10m

DATA_DIR = "data"


@st.cache_data
def load_and_cache_data():
    """Lưu cache bộ dữ liệu đã tải để tránh đọc lại nhiều lần."""
    try:
        df = load_movielens_10m(DATA_DIR)
        return df
    except FileNotFoundError:
        return None


@st.cache_resource
def build_and_cache_matrices():
    """Lưu cache ma trận thưa để tái sử dụng giữa các lần chạy lại."""
    df = load_and_cache_data()
    if df is None:
        return None, None, None, None

    user_item_matrix, users, items, user_map = build_sparse_matrix(df)

    return user_item_matrix, users, items, user_map


@st.cache_data
def load_and_cache_movies():
    """Lưu cache dữ liệu phim và ma trận thể loại."""
    try:
        d = os.path.join(DATA_DIR, "ml-10M100K")
        movies_csv = os.path.join(d, "movies.csv")
        movies_dat = os.path.join(d, "movies.dat")

        if os.path.exists(movies_csv):
            movies_df = pd.read_csv(movies_csv, encoding="utf-8")
        elif os.path.exists(movies_dat):
            movies_df = pd.read_csv(movies_dat, sep="::", engine="python", names=["movieId", "title", "genres"], encoding="latin-1")  # type: ignore
        else:
            return None, None

        if movies_df is not None:
            genre_matrix, _ = build_genre_features(movies_df)
        else:
            genre_matrix = None

        return movies_df, genre_matrix
    except Exception:
        return None, None


def build_sparse_matrix(df: pd.DataFrame):
    users = df["user"].unique()
    items = df["item"].unique()
    user_map = {u: i for i, u in enumerate(users)}
    item_map = {v: i for i, v in enumerate(items)}

    rows = df["user"].map(user_map).to_numpy()
    cols = df["item"].map(item_map).to_numpy()
    data = df["rating"].to_numpy()

    mat = csr_matrix((data, (rows, cols)), shape=(len(users), len(items)))
    return mat, users, items, user_map


def build_dense_matrix(df: pd.DataFrame):
    """Xây dựng ma trận mật độ (dense) trước khi xử lý thưa"""
    users = df["user"].unique()
    items = df["item"].unique()
    user_map = {u: i for i, u in enumerate(users)}
    item_map = {v: i for i, v in enumerate(items)}

    rows = df["user"].map(user_map).to_numpy()
    cols = df["item"].map(item_map).to_numpy()
    data = df["rating"].to_numpy()

    # Tạo ma trận đầy đủ (dense)
    dense_mat = np.zeros((len(users), len(items)))
    dense_mat[rows, cols] = data

    return dense_mat, users, items, user_map


def display_matrix_comparison(df: pd.DataFrame):
    """Hiển thị so sánh ma trận trước và sau xử lý thưa"""
    st.header("📊 So sánh ma trận: Trước vs Sau xử lý thưa")

    # Tạo ma trận
    dense_matrix, users, items, user_map = build_dense_matrix(df)
    sparse_matrix, _, _, _ = build_sparse_matrix(df)

    # Tính toán thống kê
    num_users = len(users)
    num_items = len(items)
    total_elements = num_users * num_items
    non_zero_elements = len(df)
    sparsity = (1 - non_zero_elements / total_elements) * 100

    # Hiển thị thống kê
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("👥 Users", f"{num_users:,}")
    with col2:
        st.metric("🎬 Items", f"{num_items:,}")
    with col3:
        st.metric("📦 Total Elements", f"{total_elements:,}")
    with col4:
        st.metric("🚀 Sparsity", f"{sparsity:.2f}%")

    # Số cột và user để hiển thị
    display_cols = min(100, num_items)
    display_users = min(100, num_users)

    st.info(
        "💡 **Lưu ý:** Ma trận thưa (Sparse) vẫn có các giá trị 0 khi hiển thị vì chúng ta phải chuyển đổi nó về dạng dense để xem. Sự khác biệt nằm ở việc **lưu trữ**: Sparse chỉ lưu trữ các giá trị **khác 0** trong bộ nhớ, tiết kiệm rất nhiều không gian!"
    )

    st.subheader(
        f"1️⃣ Ma trận TRƯỚC xử lý thưa (Dense Matrix) - {display_users} users × {display_cols} items"
    )
    dense_df = pd.DataFrame(
        dense_matrix[:display_users, :display_cols],
        index=[f"User_{i}" for i in range(display_users)],
        columns=[
            f"{items[i][:30]}..." if len(items[i]) > 30 else items[i]
            for i in range(display_cols)
        ],
    )
    st.dataframe(dense_df, height=400, use_container_width=True)

    st.write(f"**Kích thước ma trận Dense:** {dense_matrix.shape}")
    st.write(
        f"**Memory (ước tính):** ~{dense_matrix.nbytes / (1024**3):.2f} GB (lưu trữ tất cả giá trị bao gồm 0)"
    )

    st.subheader(
        f"2️⃣ Ma trận SAU xử lý thưa (Sparse Matrix - CSR format) - {display_users} users × {display_cols} items"
    )
    sparse_dense = sparse_matrix[:display_users, :display_cols].toarray()
    sparse_df = pd.DataFrame(
        sparse_dense,
        index=[f"User_{i}" for i in range(display_users)],
        columns=[
            f"{items[i][:30]}..." if len(items[i]) > 30 else items[i]
            for i in range(display_cols)
        ],
    )
    st.dataframe(sparse_df, height=400, use_container_width=True)

    st.write(f"**Kích thước ma trận Sparse (CSR):** {sparse_matrix.shape}")
    st.write(
        f"**Memory (ước tính):** ~{(sparse_matrix.data.nbytes + sparse_matrix.indices.nbytes + sparse_matrix.indptr.nbytes) / (1024**3):.6f} GB (chỉ lưu trữ {sparse_matrix.nnz:,} giá trị khác 0)"
    )
    st.write(f"**Non-zero elements:** {sparse_matrix.nnz:,}")
    st.write(
        f"**💾 Tiết kiệm memory: {((1 - (sparse_matrix.data.nbytes + sparse_matrix.indices.nbytes + sparse_matrix.indptr.nbytes) / dense_matrix.nbytes) * 100):.2f}%**"
    )


def recommend_movies(user, user_item_matrix, items, user_map, top_n=5, n_similar=20):
    start_time = time.time()

    # Nếu user chưa có trong dữ liệu thì không thể sinh gợi ý.
    if user not in user_map:
        return [], 0.0
    uid = user_map[user]
    user_vec = user_item_matrix.getrow(uid)

    # Tính độ tương đồng giữa user hiện tại và toàn bộ user khác.
    sims = cosine_similarity(user_vec, user_item_matrix).flatten()
    sims[uid] = 0.0
    top_users = sims.argsort()[::-1][:n_similar]

    # Gom điểm cho các item mà những user giống nhất đã thích.
    candidate_scores = {}
    for other_idx in top_users:
        sim = sims[other_idx]
        row = user_item_matrix.getrow(other_idx).toarray().flatten()
        liked = row >= 4.0
        for item_idx, liked_flag in enumerate(liked):
            if not liked_flag:
                continue
            candidate_scores[item_idx] = candidate_scores.get(item_idx, 0.0) + sim

    # Chỉ giữ lại các item mà user hiện tại chưa xem/chưa đánh giá.
    user_row = user_item_matrix.getrow(uid).toarray().flatten()
    unseen = [i for i, v in enumerate(user_row) if v == 0]

    # Sắp xếp theo điểm gợi ý giảm dần và lấy top N phim.
    ranked = sorted(
        ((idx, score) for idx, score in candidate_scores.items() if idx in unseen),
        key=lambda x: x[1],
        reverse=True,
    )
    top = [items[idx] for idx, _ in ranked[:top_n]]
    elapsed = time.time() - start_time
    return top, elapsed


def recommend_movies_item_item(
    user,
    user_item_matrix,
    items,
    user_map,
    top_n=5,
    n_similar=20,
    min_rating=4.0,
):
    start_time = time.time()

    # Nếu user chưa có trong dữ liệu thì không thể sinh gợi ý.
    if user not in user_map:
        return [], 0.0

    uid = user_map[user]
    user_row = user_item_matrix.getrow(uid).toarray().flatten()

    # Lấy các item mà user đã thích để làm “seed” cho gợi ý item-item.
    liked_items = [idx for idx, rating in enumerate(user_row) if rating >= min_rating]
    if not liked_items:
        return [], 0.0

    # Chuyển ma trận user-item sang item-user để so sánh mức tương đồng giữa các item.
    item_item_matrix = user_item_matrix.T.tocsr()
    candidate_scores = {}

    for item_idx in liked_items:
        item_vec = item_item_matrix.getrow(item_idx)

        # Tìm các item giống nhất với item mà user đã thích.
        sims = cosine_similarity(item_vec, item_item_matrix).flatten()
        sims[item_idx] = 0.0

        top_item_indices = sims.argsort()[::-1][:n_similar]
        for other_idx in top_item_indices:
            sim = sims[other_idx]
            # Cộng dồn điểm theo độ giống và điểm rating gốc của user.
            candidate_scores[other_idx] = (
                candidate_scores.get(other_idx, 0.0) + sim * user_row[item_idx]
            )

    # Chỉ đề xuất item user chưa từng đánh giá.
    unseen = [i for i, rating in enumerate(user_row) if rating == 0]
    # Xếp hạng theo điểm tổng hợp và lấy top N kết quả tốt nhất.
    ranked = sorted(
        ((idx, score) for idx, score in candidate_scores.items() if idx in unseen),
        key=lambda x: x[1],
        reverse=True,
    )
    top = [items[idx] for idx, _ in ranked[:top_n]]
    elapsed = time.time() - start_time
    return top, elapsed


def build_genre_features(movies_df):
    if "genres" not in movies_df.columns:
        return None, None

    genres_text = movies_df["genres"].fillna("").str.replace("|", " ")
    vectorizer = TfidfVectorizer(token_pattern=r"\b[a-zA-Z\-]+\b")
    genre_matrix = vectorizer.fit_transform(genres_text)
    return genre_matrix, vectorizer


def recommend_movies_content_based(
    user, user_history_df, movies_df, genre_matrix, top_n=10, min_rating=4.0
):
    start_time = time.time()

    # Lấy danh sách phim user đã thích theo ngưỡng rating tối thiểu.
    liked_movies = user_history_df[
        (user_history_df["user"] == user) & (user_history_df["rating"] >= min_rating)
    ]["item"].tolist()

    # Nếu user chưa từng thích phim nào thì không có tín hiệu để xây dựng hồ sơ.
    if not liked_movies:
        return [], 0.0

    # Tìm các chỉ số tương ứng trong movies_df để lấy vector thể loại.
    liked_indices = []
    for movie in liked_movies:
        if movie in movies_df["title"].values:
            idx = movies_df[movies_df["title"] == movie].index[0]
            liked_indices.append(idx)

    # Nếu không map được phim nào sang dữ liệu phim thì dừng lại.
    if not liked_indices:
        return [], 0.0

    # Lấy các vector thể loại của phim đã thích và tính “hồ sơ” trung bình của user.
    liked_genre_vecs = genre_matrix[liked_indices]
    avg_profile = liked_genre_vecs.mean(axis=0)
    avg_profile = np.asarray(avg_profile).flatten()

    # Tính độ tương đồng giữa hồ sơ user và toàn bộ phim trong không gian thể loại.
    sims = cosine_similarity([avg_profile], genre_matrix).flatten()

    # Sắp xếp phim theo độ giống giảm dần.
    ranked_indices = sims.argsort()[::-1]
    recommendations = []

    # Chỉ lấy các phim chưa nằm trong danh sách phim user đã thích.
    for idx in ranked_indices:
        movie_title = movies_df.iloc[idx]["title"]
        if movie_title not in liked_movies and len(recommendations) < top_n:
            recommendations.append(movie_title)

    # Trả về danh sách gợi ý cùng thời gian xử lý.
    elapsed = time.time() - start_time
    return recommendations, elapsed


def main():
    st.title("🎬 Recommender System Demo — MovieLens 10M")

    # Tải bộ dữ liệu đã được cache
    df = load_and_cache_data()

    if df is None:
        st.warning("MovieLens 10M dataset not found in the workspace.")
        if st.button("Download MovieLens 10M now"):
            with st.spinner(
                "Downloading and extracting dataset (may take several minutes)..."
            ):
                subprocess.check_call([sys.executable, "download_movielens.py"])
            st.experimental_rerun()
        st.stop()

    st.success("Loaded MovieLens data — building model (this may take a moment)")

    # Dựng các ma trận đã được cache
    result = build_and_cache_matrices()
    if result[0] is None:
        st.error("Failed to build models. Please check the dataset.")
        st.stop()

    user_item_matrix, users, items, user_map = result

    # Tải dữ liệu phim và ma trận thể loại đã được cache
    movies_df, genre_matrix = load_and_cache_movies()

    # === PHẦN 0: SO SÁNH MA TRẬN TRƯỚC VÀ SAU XỬ LÝ THƯA ===
    if st.checkbox("🔍 Xem So sánh Ma trận (Dense vs Sparse)", value=False):
        display_matrix_comparison(df)

    st.divider()

    st.header("📍 User-User Collaborative Filtering")
    user = st.selectbox("Select User", list(users))

    if st.button("Get Recommendations"):
        with st.spinner("Computing recommendations..."):
            recs, elapsed_time = recommend_movies(
                user, user_item_matrix, items, user_map, top_n=10
            )

        if recs:
            st.success(f"Recommended movies for user {user} (⏱️ {elapsed_time:.4f}s):")
            for i, movie in enumerate(recs, 1):
                st.write(f"{i}. {movie}")
        else:
            st.warning("Không có gợi ý phù hợp 😢")

    # === PHẦN 2: ITEM-ITEM COLLABORATIVE FILTERING ===
    st.header("📍 Item-Item Collaborative Filtering")
    item_user = st.selectbox(
        "Select User for Item-Item CF", list(users), key="item_item_user"
    )

    user_history = df[(df["user"] == item_user) & (df["rating"] >= 4.0)][
        ["item", "rating"]
    ]
    with st.expander("Xem các item user đã thích"):
        if not user_history.empty:
            st.dataframe(
                user_history.sort_values("rating", ascending=False).head(10),
                use_container_width=True,
            )
        else:
            st.info("User này chưa có item được xem là liked (rating >= 4.0).")

    if st.button("Get Item-Item Recommendations"):
        with st.spinner("Computing item-item recommendations..."):
            item_recs, elapsed_time = recommend_movies_item_item(
                item_user,
                user_item_matrix,
                items,
                user_map,
                top_n=10,
            )

        if item_recs:
            st.success(
                f"Recommended movies for user {item_user} based on item-item CF (⏱️ {elapsed_time:.4f}s):"
            )
            for i, movie in enumerate(item_recs, 1):
                st.write(f"{i}. {movie}")
        else:
            st.warning("Không đủ item đã thích để tạo gợi ý item-item 😢")

    # === PHẦN 3: CONTENT-BASED FILTERING ===
    if genre_matrix is not None and movies_df is not None:
        st.header("🎯 Content-Based Filtering")
        content_user = st.selectbox(
            "Select User for Content-Based CF", list(users), key="content_based_user"
        )

        content_history = df[(df["user"] == content_user) & (df["rating"] >= 4.0)][
            ["item", "rating"]
        ]
        with st.expander("Xem các item user đã thích (dựa nội dung)"):
            if not content_history.empty:
                st.dataframe(
                    content_history.sort_values("rating", ascending=False).head(10),
                    use_container_width=True,
                )
            else:
                st.info("User này chưa có item được xem là liked (rating >= 4.0).")

        if st.button("Get Content-Based Recommendations"):
            with st.spinner("Computing content-based recommendations..."):
                content_recs, elapsed_time = recommend_movies_content_based(
                    content_user,
                    df,
                    movies_df,
                    genre_matrix,
                    top_n=10,
                )

            if content_recs:
                st.success(
                    f"Recommended movies for user {content_user} based on content-based CF (⏱️ {elapsed_time:.4f}s):"
                )
                for i, movie in enumerate(content_recs, 1):
                    st.write(f"{i}. {movie}")
            else:
                st.warning("Không thể tạo gợi ý dựa trên nội dung 😢")
    else:
        st.warning("⚠️ Content-based filtering không khả dụng (thiếu dữ liệu genres).")


if __name__ == "__main__":
    main()

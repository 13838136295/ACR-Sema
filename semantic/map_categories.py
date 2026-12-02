"""Map catalog POIs to category strings in aligned check-ins."""

import argparse
import ast
import json
import os
import pickle
from collections import Counter

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def recover_category_name(value):
    """Read a category name from a Gowalla category value."""
    text = str(value).strip()
    if not text:
        return "Unknown"
    if text.startswith("[") and text.endswith("]"):
        try:
            entries = ast.literal_eval(text)
            if isinstance(entries, list) and entries and isinstance(entries[0], dict):
                name = entries[0].get("name")
                if name:
                    return str(name).strip()
        except (SyntaxError, ValueError):
            pass
    return text


def load_raw_venues(raw_file, fmt):
    """Read and deduplicate venues by their source POI IDs."""
    if fmt == "tsmc":
        frame = pd.read_csv(raw_file, sep="\t", header=None, encoding="latin-1",
                            names=["user", "poi", "catid", "catname", "lat", "lon", "tz", "time"])
        frame = frame.dropna(subset=["lat", "lon", "catname"])
        venues = {}
        for _, row in frame.iterrows():
            venues[str(row["poi"])] = (float(row["lat"]), float(row["lon"]), str(row["catname"]).strip())
        return list(venues.values())
    elif fmt == "gowalla":
        frame = pd.read_csv(raw_file)
        lat_col = "Latitude" if "Latitude" in frame.columns else "latitude"
        lon_col = "Longitude" if "Longitude" in frame.columns else "longitude"
        poi_col = "PoiId" if "PoiId" in frame.columns else "poi_id"
        cat_col = "PoiCategoryId" if "PoiCategoryId" in frame.columns else "category"
        frame = frame.dropna(subset=[lat_col, lon_col])
        venues = {}
        for _, row in frame.iterrows():
            venues[str(row[poi_col])] = (float(row[lat_col]), float(row[lon_col]),
                                         recover_category_name(row[cat_col]))
        return list(venues.values())
    else:
        raise ValueError("不支持的原始文件格式: {}".format(fmt))


def haversine_m(lon1, lat1, lon2, lat2):
    """Compute Haversine distance in metres."""
    lon1, lat1, lon2, lat2 = map(np.radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2 * 6371000.0 * np.arcsin(np.sqrt(a))


def main():
    parser = argparse.ArgumentParser(description="POI idx 到原始类别名的坐标匹配")
    parser.add_argument("--dataset", default="NYC", choices=["NYC", "TKY", "CA"])
    parser.add_argument("--coords", default=None, help="DCHL 坐标 pkl，默认 datasets/{DS}/{DS}_pois_coos_poi_zero.pkl")
    parser.add_argument("--raw", required=True, help="Raw check-in file")
    parser.add_argument("--format", default=None, choices=["tsmc", "gowalla"], help="原始文件格式，默认按数据集推断")
    parser.add_argument("--out", default=None, help="输出 JSON 路径")
    parser.add_argument("--vote-radius", type=float, default=50.0, help="近邻投票半径（米）")
    parser.add_argument("--fallback-radius", type=float, default=500.0, help="投票失败时最近邻回退半径（米）")
    parser.add_argument("--k", type=int, default=30, help="KDTree 查询近邻数")
    args = parser.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.dirname(here)
    coords_path = args.coords or os.path.join(base_dir, "datasets", args.dataset,
                                              "{}_pois_coos_poi_zero.pkl".format(args.dataset))
    raw_path = args.raw
    fmt = args.format or ("gowalla" if args.dataset == "CA" else "tsmc")
    out_path = args.out or os.path.join(here, "语义数据", args.dataset, "poi类别映射.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    with open(coords_path, "rb") as f:
        pois_coos = pickle.load(f)
    num_pois = len(pois_coos)
    poi_xy = np.zeros((num_pois, 2), dtype=np.float64)
    for poi_idx in range(num_pois):
        lat, lon = pois_coos[poi_idx]
        poi_xy[poi_idx, 0] = lat
        poi_xy[poi_idx, 1] = lon
    print("[信息] DCHL POI 数量: {}".format(num_pois))

    venues = load_raw_venues(raw_path, fmt)
    venue_xy = np.array([[v[0], v[1]] for v in venues], dtype=np.float64)
    venue_cat = [v[2] for v in venues]
    print("[信息] 原始去重场地数量: {}".format(len(venues)))

    tree = cKDTree(venue_xy)
    dist_deg, idx_nn = tree.query(poi_xy, k=min(args.k, len(venues)))
    dist_deg = np.atleast_2d(dist_deg)
    idx_nn = np.atleast_2d(idx_nn)

    mapping = {}
    n_exact = n_vote = n_fallback = n_unknown = 0
    for poi_idx in range(num_pois):
        lat, lon = poi_xy[poi_idx]
        cand_rows = idx_nn[poi_idx]
        cand_dists = [haversine_m(lon, lat, venue_xy[j, 1], venue_xy[j, 0]) for j in cand_rows]

        if cand_dists[0] <= 1.5:
            mapping[poi_idx] = venue_cat[cand_rows[0]]
            n_exact += 1
            continue

        votes = Counter()
        for j, d_m in zip(cand_rows, cand_dists):
            if d_m <= args.vote_radius:
                votes[venue_cat[j]] += 1.0 / (d_m + 1.0)
        if votes:
            mapping[poi_idx] = votes.most_common(1)[0][0]
            n_vote += 1
            continue

        if cand_dists[0] <= args.fallback_radius:
            mapping[poi_idx] = venue_cat[cand_rows[0]]
            n_fallback += 1
            continue

        mapping[poi_idx] = "Unknown"
        n_unknown += 1

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in mapping.items()}, f, ensure_ascii=False, indent=1)

    print("[结果] 精确匹配: {}/{} ({:.1f}%)".format(n_exact, num_pois, 100.0 * n_exact / num_pois))
    print("[结果] 近邻投票: {}/{} ({:.1f}%)".format(n_vote, num_pois, 100.0 * n_vote / num_pois))
    print("[结果] 最近邻回退: {}/{} ({:.1f}%)".format(n_fallback, num_pois, 100.0 * n_fallback / num_pois))
    print("[结果] 未匹配 Unknown: {}/{} ({:.1f}%)".format(n_unknown, num_pois, 100.0 * n_unknown / num_pois))
    cat_counter = Counter(mapping.values())
    print("[信息] 不同类别数: {}".format(len(cat_counter)))
    print("[信息] Top10 类别: {}".format(cat_counter.most_common(10)))
    print("[输出] 映射文件已保存: {}".format(out_path))


if __name__ == "__main__":
    main()

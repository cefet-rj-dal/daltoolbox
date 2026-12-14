# Density-Based Clustering Examples

This block separates methods that detect dense regions from those that force every instance into a centroid or medoid partition.

- [10-density-dbscan.md](/examples/clustering/density/10-density-dbscan.md) - `clu_dbscan`: groups dense neighborhoods and can leave noise points unassigned.
- [11-density-hdbscan.md](/examples/clustering/density/11-density-hdbscan.md) - `cluster_hdbscan`: hierarchical density-based clustering across varying density levels without a fixed `eps`.
- [12-density-optics.md](/examples/clustering/density/12-density-optics.md) - `cluster_optics`: reachability ordering with Xi steepness-based leaf cluster extraction.

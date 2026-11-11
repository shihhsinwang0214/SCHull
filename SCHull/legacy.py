"""The original SCHull implementation, used for the ICLR 2025 experiments.

Kept unchanged so that preprocessed datasets and trained checkpoints stay
reproducible:

* ``SCHull().get_schull(pos, atom_types)`` -- the molecule repository's
  version (5 return values; QM9 / MD17 experiments),
* ``SCHull().get_schull_unit(pos)`` -- the SCHull4Science version (3 return
  values; protein experiments).

New code should use :func:`SCHull.build`, which follows the paper for the
degenerate cases (App. D-E), keeps every atom, merges coplanar hull faces and
returns the dihedral angles of Eq. (5). On generic inputs (no point on the
centroid, no two on the same ray, no four coplanar directions) both give the
same edges.
"""
from abc import ABCMeta

import numpy as np
from scipy.spatial import ConvexHull

class Qhull(metaclass=ABCMeta):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def get_chull_graph(self, data, rank, n, *args, **kwargs):
        if n==1:
            return np.array([])
        elif n==2:
            return np.array([[0,1]])
        elif n==3:
            return np.array([[0,1],[1,2],[2,0]])
        else:
            hull =  ConvexHull(data,qhull_options='QJ')
            if hull.simplices[0].shape[0]==3:
                edges = set()
                for simplex in hull.simplices:
                    for i in range(3):
                        edge = sorted([simplex[i], simplex[(i + 1) % 3]])
                        edges.add(tuple(edge))
                return np.array(list(edges))
            else:
                return hull.simplices


def build_adjacency_list(edges):
    adj_list = {}
    for edge in edges:
        a, b = edge
        if a not in adj_list:
            adj_list[a] = []
        if b not in adj_list:
            adj_list[b] = []
        adj_list[a].append(b)
        adj_list[b].append(a)
    for key in adj_list:
        adj_list[key].sort()
    adj_list = dict(sorted(adj_list.items()))
    return adj_list

def get_key(dct, value):
    keys = []
    for key, val in dct.items():
        if val == value:
            keys.append(key)
    return keys

def direct_graph(edges):
    dg = []
    for edge in edges:
        dg.append(list(edge))
        dg.append(list(edge[::-1]))
    return dg

def custom_round(number, tolerance):
    k = int(-np.log10(tolerance))
    return round(number, k)

def list_rotate(lst):
    idx = lst.index(min(lst))
    return lst[idx:] + lst[:idx]

class Molecule:
    def __init__(self, data=None, cat_data=None):
        self.pos = data
        self.z = cat_data

class SCHull(metaclass=ABCMeta):
    """Legacy SCHull graph builder.

    Example
    -------
    >>> import numpy as np
    >>> from SCHull import SCHull
    >>> pos = np.random.rand(10, 3) * 10
    >>> z = np.zeros(10, dtype=int)
    >>> pos_c, z_c, edge_index, edge_attr, radial = SCHull().get_schull(pos, z)

    See :meth:`get_schull` for the meaning of the outputs. New code should use
    :func:`SCHull.schull_graph` instead.
    """

    def __init__(self, tol=1e-2, *args, **kwargs):
        super().__init__()
        self.tol = tol
        self.chull = Qhull()

    def align_center(self, pointcloud):
        return pointcloud - np.mean(pointcloud,axis=0)

    def get_hull_geometric_info(self, shell_data, 
                                adj_list,
                                shell_rank):
        # Project edges onto relative plane
        s_feature = {}

        for point in adj_list.keys():
            r_ij = shell_data[adj_list[point]]-shell_data[point]
            if shell_rank == 1:
                d_ij = np.zeros_like(np.linalg.norm(r_ij, axis=1))
            else:
                d_ij = np.linalg.norm(r_ij, axis=1)
            lst = {}
            for ct in range(len(r_ij)):
                lst[adj_list[point][ct]] = (
                                            d_ij[ct],
                                            (r_ij[ct][0],
                                             r_ij[ct][1],
                                             r_ij[ct][2],
                                             )
                                            )

            s_feature[point] = lst
        return s_feature


    def check_type(self, data, *args, **kwargs):
        if hasattr(data, "detach"):  # torch.Tensor (torch is optional)
            return data.detach().cpu().numpy()
        elif isinstance(data, np.ndarray):
            return data
        else:
            raise TypeError(f"Data type not supported {type(data)}")

    def project_sphere(self, data, cat_data, *args, **kwargs):

        distances = np.linalg.norm(data, axis=1, keepdims=False)
        temp =  data/np.linalg.norm(data, axis=1, keepdims=True)
        arr, key = np.unique(temp, axis=0, return_inverse=True)

        # record which node projected
        proj_index_record = {}
        for k in range(len(key)):
            proj_index_record[key[k]] = []
        for k in range(len(key)):
            proj_index_record[key[k]].append(k)

        encoding = {}
        dists_hash = {}
        for val in set(key):
            dists = [(custom_round(d,self.tol), custom_round(c,self.tol))  for d,c in zip(distances[key==val],cat_data[key==val])]
            dists = tuple(sorted(dists))
            if dists not in dists_hash:
                dists_hash[dists] = id(dists)

            encoding[val] = dists_hash[dists]
        
        proj_index_record_reverse = {}
        for key in proj_index_record:
            for i in range(len(proj_index_record[key])):
                proj_index_record_reverse[proj_index_record[key][i]] = key

        return dists_hash, encoding, arr, proj_index_record, proj_index_record_reverse

    def get_recover_adj(self,
                        adj_list,
                        shell_data_proj_id_rcrd):
        # step one
        recover_adj_list_1 = {}
        for key in adj_list:
            recover_key = shell_data_proj_id_rcrd[key]
            for k in range(len(recover_key)):
                recover_adj_list_1[recover_key[k]] = adj_list[key]
        
        recover_adj_list_2 = {}
        for key in recover_adj_list_1:
            lst = recover_adj_list_1[key]
            temp = []
            for k in range(len(lst)):
                temp += shell_data_proj_id_rcrd[lst[k]]
            temp.sort()
            recover_adj_list_2[key] = temp
        
        recover_adj_list_2 = dict(sorted(recover_adj_list_2.items()))
        # for key in recover_adj_list_2:
        #     recover_adj_list_2[key].sort()
        return recover_adj_list_2
    
    def get_merged_edge_index(self,
                              adj_list,
                              shell_data_proj_id_rcrd,
                              data_edge_index):
        # step one
        recover_adj_list_1 = {}
        for key in adj_list:
            recover_key = shell_data_proj_id_rcrd[key]
            for k in range(len(recover_key)):
                recover_adj_list_1[recover_key[k]] = adj_list[key]
        
        recover_adj_list_2 = {}
        for key in recover_adj_list_1:
            lst = recover_adj_list_1[key]
            temp = []
            for k in range(len(lst)):
                temp += shell_data_proj_id_rcrd[lst[k]]
            recover_adj_list_2[key] = temp

        edge_node = np.unique(data_edge_index[0])
        data_edge_index_list = {}
        for k in range(len(edge_node)):
            data_edge_index_list[edge_node[k]] = []
        for k in range(len(data_edge_index[0])):
            data_edge_index_list[int(data_edge_index[0][k])].append(int(data_edge_index[1][k]))

        for key in recover_adj_list_2:
            lst = data_edge_index_list[key]
            for ik in range(len(lst)):
                if lst[ik] not in recover_adj_list_2[key]:
                    recover_adj_list_2[key].append(lst[ik])
        
        return recover_adj_list_2
    
    def merge_coord_info(self, 
                         data, s_feature, 
                         shell_data_proj_id_rcrd):
        new_coord_fea = {}
        for key in shell_data_proj_id_rcrd:
            for k in range(len(shell_data_proj_id_rcrd[key])):
                key_ = shell_data_proj_id_rcrd[key][k]
                new_coord_fea[key_] = {'R': np.linalg.norm(data[key_])}

        return new_coord_fea

    def get_radial_arr(self, data):
        radial_arr = []
        for i in range(len(data)):
            radial_arr.append(np.linalg.norm(data[i]))
        return radial_arr

    def adj_arr(self, adj_list):
        arr = [[], []]
        for key in adj_list:
            temp = adj_list[key].copy()
            for k in range(len(temp)):
                arr[0].append(int(key))
                arr[1].append(int(temp[k]))
        return arr
    
    def edge_attr_arr(self, s_feature, 
                      proj_id_rcrd_rvrs,
                      edge_index_hull):

        attr_arr = []
        for i in range(len(edge_index_hull[0])):
            key1 = proj_id_rcrd_rvrs[edge_index_hull[0][i]]
            key2 = proj_id_rcrd_rvrs[edge_index_hull[1][i]]
            temp = s_feature[key1][key2]
            # attr_arr.append(
            #         [temp[0], 
            #          temp[1][0], 
            #          temp[1][1]]
            #     )
            attr_arr.append(
                    [temp[0], 
                    temp[1][0], 
                    temp[1][1], 
                    temp[1][2]]
                )
        return attr_arr

    def get_schull(self, data, cat_data, data_edge_index=None, *args, **kwargs):
        """Build the SCHull graph of one molecule (legacy behaviour).

        Parameters
        ----------
        data : np.ndarray or torch.Tensor, shape (N, 3)
            Atom positions.
        cat_data : np.ndarray, shape (N,)
            Atom types (only filtered alongside ``data``; not used for edges).

        Returns
        -------
        pos : np.ndarray, shape (M, 3)
            Positions **centered at the centroid**, with atoms closer than
            ``tol`` to the centroid removed (so ``M <= N``).
        atom_types : np.ndarray, shape (M,)
            ``cat_data`` with the same atoms removed.
        edge_index : list of two lists, shape (2, E)
            Directed SCHull edges, indexing into the returned ``pos``
            (not the input!). Both directions are included.
        edge_attr : list, shape (E, 4)
            ``[|u_t - u_s|, (u_t - u_s)_x, (u_t - u_s)_y, (u_t - u_s)_z]``
            where ``u`` are unit directions from the centroid.
        radial : list, shape (M,)
            Distance of each returned atom to the centroid.
        """
        data = self.check_type(data)  # Assert Type
        data = self.align_center(data)  # Assert Centered
        indices = np.linalg.norm(data, axis=1) > self.tol
        data = data[indices]
        cat_data = cat_data[indices]

        # PROJECT ONTO SPHERE
        dist_hash, r_encoding, shell_data, shell_data_proj_id_rcrd, shell_data_proj_id_rcrd_rvrs = \
            self.project_sphere(data, cat_data, *args, **kwargs)

        # GET CONVEX HULL
        shell_rank = np.linalg.matrix_rank(shell_data, tol=self.tol)
        shell_n = shell_data.shape[0]
        shell_graph = self.chull.get_chull_graph(shell_data, shell_rank, shell_n)

        # GET GEOMETRIC ENCODING
        adj_list = build_adjacency_list(shell_graph)

        s_feature = self.get_hull_geometric_info(shell_data,
                                                 adj_list,
                                                 shell_rank,
                                                 )

        rcvr_adj_list = self.get_recover_adj(adj_list, shell_data_proj_id_rcrd)

        edge_index_hull = self.adj_arr(rcvr_adj_list)

        edge_attr_hull = self.edge_attr_arr(s_feature,
                                            shell_data_proj_id_rcrd_rvrs,
                                            edge_index_hull)
        radial_arr = self.get_radial_arr(data)

        return data, cat_data, edge_index_hull, edge_attr_hull, radial_arr

    def get_schull_unit(self, data, *args, **kwargs):
        """The SCHull4Science variant of :meth:`get_schull` (protein experiments).

        Returns:
            pos: positions centered at the centroid, atoms within ``tol`` of
                it removed.
            pos_unit: ``(M, 3)`` the unit direction of every returned atom
                (atoms on the same ray share it).
            edge_index: list of two lists, SCHull edges indexing ``pos``.
        """
        data = self.check_type(data)
        data = self.align_center(data)
        data = data[np.linalg.norm(data, axis=1) > self.tol]
        temp = data / np.linalg.norm(data, axis=1, keepdims=True)
        arr, key = np.unique(temp, axis=0, return_inverse=True)
        key = key.reshape(-1)
        proj_index_record = {}
        for k in range(len(key)):
            proj_index_record.setdefault(key[k], []).append(k)
        data_unit = arr[key]
        shell_rank = np.linalg.matrix_rank(arr, tol=self.tol)
        shell_graph = self.chull.get_chull_graph(arr, shell_rank, arr.shape[0])
        adj_list = build_adjacency_list(shell_graph)
        edge_index_hull = self.adj_arr(self.get_recover_adj(adj_list, proj_index_record))
        return data, data_unit, edge_index_hull

import torch
import numpy as np
import networkx as nx
from GraphRicciCurvature.OllivierRicci import OllivierRicci
import os
from tqdm import tqdm

def add_complex_curvature(data):
    complex_edge_index = torch.cat([data.edge_index_intra, data.edge_index_inter], dim=1)
    complex_edge_index = complex_edge_index.t().cpu().numpy()
    sorted_index = np.lexsort((complex_edge_index[:, 1], complex_edge_index[:, 0]))
    edge_index_sorted = torch.from_numpy(complex_edge_index[sorted_index]).t()
    
    G_complex = nx.Graph()
    num_nodes = len(data.split)
    G_complex.add_nodes_from(range(num_nodes))
    G_complex.add_edges_from(edge_index_sorted.t().tolist())
    orc_complex = OllivierRicci(G_complex, alpha=0.5, verbose="ERROR")
    orc_complex.compute_ricci_curvature()

    curvature_complex = []  
    for i in range(edge_index_sorted.size(1)):
        u, v = edge_index_sorted[0, i].item(), edge_index_sorted[1, i].item()
        curv = orc_complex.G[u][v]['ricciCurvature']
        curvature_complex.append(curv)
    curvature_complex = torch.tensor(curvature_complex, dtype=torch.float32)
 
    node_curvature = []
    for i in range(num_nodes):
        if i in orc_complex.G.nodes:
            curv = orc_complex.G.nodes[i].get('ricciCurvature', 0.0)
            node_curvature.append(curv)
        else:
            node_curvature.append(0.0)
    node_curvature = torch.tensor(node_curvature, dtype=torch.float32)
    
    node_features = data.x
    node_features_with_curvature = torch.cat((node_features, node_curvature.unsqueeze(1)), dim=1)
    
    data.complex_edge_index = edge_index_sorted
    data.complex_edge_curvature = curvature_complex.unsqueeze(1)
    data.x_with_curvature = node_features_with_curvature

    return data
    
def process_cohotnet_graphs(root_dir):
    pyg_path = []
    for root, _, files in os.walk(root_dir):
        for fname in files:
            if fname.startswith("Graph_CoHOTNet") and fname.endswith("curv.pyg"):
                path = os.path.join(root, fname)
                pyg_path.append(path)
    
    for path in tqdm(pyg_path, desc=f"Processing {root_dir}"):
            data = torch.load(path)
            data = add_complex_curvature(data)
            torch.save(data, path)

if __name__ == '__main__':
    root_dir = './data/test2013'

    process_cohotnet_graphs(root_dir)


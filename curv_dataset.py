import os
import torch
import networkx as nx
from GraphRicciCurvature.OllivierRicci import OllivierRicci

def add_ricci_curvature(data):
    num_lig_nodes = (data.split==0).sum().item()
    num_pro_nodes = (data.split==1).sum().item()
    mask_lig = data.split[data.edge_index_intra[0]] == 0
    mask_pro = data.split[data.edge_index_intra[0]] == 1
    edge_index_intra_lig = data.edge_index_intra[:, mask_lig]
    edge_index_intra_pro = data.edge_index_intra[:, mask_pro]
    edge_index_intra_pro[0]-= num_lig_nodes
    edge_index_intra_pro[1]-= num_lig_nodes


    G_lig = nx.DiGraph()
    G_lig.add_nodes_from(range(num_lig_nodes))
    G_lig.add_edges_from(edge_index_intra_lig.t().tolist()) 
    orc_lig = OllivierRicci(G_lig, alpha=0.5, verbose="ERROR")
    orc_lig.compute_ricci_curvature() 

    curvature_lig = []
    for i in range(edge_index_intra_lig.size(1)):
        u, v = edge_index_intra_lig[0, i].item(), edge_index_intra_lig[1, i].item()
        curv = orc_lig.G[u][v]['ricciCurvature']
        curvature_lig.append(curv)
    curvature_lig = torch.tensor(curvature_lig, dtype=torch.float32)

    G_pro = nx.DiGraph()
    G_pro.add_nodes_from(range(num_pro_nodes)) 
    G_pro.add_edges_from(edge_index_intra_pro.t().tolist()) 
    orc_pro = OllivierRicci(G_pro, alpha=0.5, verbose="ERROR")
    orc_pro.compute_ricci_curvature() 

    curvature_pro = []
    for i in range(edge_index_intra_pro.size(1)):
        u, v = edge_index_intra_pro[0, i].item(), edge_index_intra_pro[1, i].item()
        curv = orc_pro.G[u][v]['ricciCurvature']
        curvature_pro.append(curv)
    curvature_pro = torch.tensor(curvature_pro, dtype=torch.float32)

    data.curvature_intra_lig = curvature_lig.unsqueeze(1) 
    data.curvature_intra_pro = curvature_pro.unsqueeze(1) 
    # data.edge_index_intra_lig = edge_index_intra_lig
    # data.edge_index_intra_pro = edge_index_intra_pro
    # data.num_lig_nodes = num_lig_nodes
    # data.num_pro_nodes = num_pro_nodes
    return data
    

def process_cohotnet_graphs(root_dir):
    for root, _, files in os.walk(root_dir):
        for fname in files:
            if fname.startswith("Graph_CoHOTNet") and fname.endswith(".pyg"):
                path = os.path.join(root, fname)
                save_path = path.replace(".pyg", "_curv.pyg")
                print(f"Processing file: {path}")
                data = torch.load(path)
                data = add_ricci_curvature(data)
                torch.save(data, save_path)

if __name__ == "__main__":
    graph_path = './data/test2013'
    process_cohotnet_graphs(graph_path)

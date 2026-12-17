import os
import pandas as pd
import torch
from CoHOTNet import CoHOTNet
from dataset_CoHOTNet import GraphDataset, PLIDataLoader
import numpy as np
from utils import *
from sklearn.metrics import mean_squared_error
from scipy.stats import spearmanr
from glob import glob
import re

def val(model, dataloader, device):

    model.eval()

    pred_list = []
    label_list = []
    for data in dataloader:
        data = data.to(device)
        with torch.no_grad():
            pred = model(data)
            label = data.y
            pred_list.append(pred.detach().cpu().numpy())
            label_list.append(label.detach().cpu().numpy())
            
    pred = np.concatenate(pred_list, axis=0)
    label = np.concatenate(label_list, axis=0)

    coff = np.corrcoef(pred, label)[0, 1]
    rmse = np.sqrt(mean_squared_error(label, pred))
    Spea = spearmanr(pred, label)[0]

    model.train()

    return pred, label, rmse, coff, Spea
    
data_root = './data'
graph_type = 'Graph_CoHOTNet'
batch_size = 128

for red_node in [1]:
    valid_dir = os.path.join(data_root, 'valid')
    test2013_dir = os.path.join(data_root, 'test2013')
    test2016_dir = os.path.join(data_root, 'test2016')
    test2019_dir = os.path.join(data_root, 'test2019')
    csar_dir = os.path.join(data_root, 'csar')
    casf2016_dir = os.path.join(data_root, 'test2016')

    valid_df = pd.read_csv(os.path.join(data_root, 'valid.csv'))
    test2013_df = pd.read_csv(os.path.join(data_root, 'test2013.csv'))
    test2016_df = pd.read_csv(os.path.join(data_root, 'test2016.csv'))
    test2019_df = pd.read_csv(os.path.join(data_root, 'test2019.csv'))
    csar_df = pd.read_csv(os.path.join(data_root, 'csar.csv'))
    casf2016_df = pd.read_csv(os.path.join(data_root, 'casf2016.csv'))

    valid_set = GraphDataset(valid_dir, valid_df, graph_type=graph_type, create=False)
    test2013_set = GraphDataset(test2013_dir, test2013_df, graph_type=graph_type, create=False)
    test2016_set = GraphDataset(test2016_dir, test2016_df, graph_type=graph_type, create=False)
    test2019_set = GraphDataset(test2019_dir, test2019_df, graph_type=graph_type, create=False)
    csar_set = GraphDataset(csar_dir, csar_df, graph_type=graph_type, create=False)
    casf2016_set = GraphDataset(casf2016_dir, casf2016_df, graph_type=graph_type, create=False)

    valid_loader = PLIDataLoader(valid_set, batch_size=batch_size, shuffle=False, num_workers=4)
    test2016_loader = PLIDataLoader(test2016_set, batch_size=batch_size, shuffle=False, num_workers=4)
    test2013_loader = PLIDataLoader(test2013_set, batch_size=batch_size, shuffle=False, num_workers=4)
    test2019_loader = PLIDataLoader(test2019_set, batch_size=batch_size, shuffle=False, num_workers=4)
    csar_loader = PLIDataLoader(csar_set, batch_size=batch_size, shuffle=False, num_workers=4)
    casf2016_loader = PLIDataLoader(casf2016_set, batch_size=batch_size, shuffle=False, num_workers=4)

    columns = ['Model', 'Valid RMSE', 'Valid R', 'Valid Spea', 'Test2013 RMSE', 'Test2013 R', 'Test2013 Spea', 
               'Test2016 RMSE', 'Test2016 R', 'Test2016 Spea', 'Test2019 RMSE', 'Test2019 R', 'Test2019 Spea', 
               'CSAR RMSE', 'CSAR R', 'CSAR Spea', 'CASF2016 RMSE', 'CASF2016 R', 'CASF2016 Spea']
    results_df = pd.DataFrame(columns=columns)

    models = ['CoHOTNet']
    model_root = './best_model'
    device = torch.device('cuda:0')
    epoch_file_pattern = re.compile(r'epoch-(\d+)')

    for model_name in models:
        i = 0
        model_dir = sorted(glob(os.path.join(model_root, f'*repeat*')))
        for md in model_dir:
            folder = os.path.join(md, 'model')
            model_list = [f for f in os.listdir(folder) if os.path.isfile(os.path.join(folder, f))]
            model_list = [f for f in model_list if epoch_file_pattern.match(f)]
            model_list.sort(key=lambda x: int(epoch_file_pattern.search(x).group(1)), reverse=True)
            if model_list:
                latest_epoch_model = model_list[0]
                latest_epoch_model_path = os.path.join(folder, latest_epoch_model)
            model = CoHOTNet(35, 256).to(device)
           
            load_model_dict(model, latest_epoch_model_path)
            keys = model.state_dict().keys()
            model = model.cuda()

            predvalid, labelvalid, valid_rmse, valid_coff, valid_spea = val(model, valid_loader, device)
            pred2013, label2013, test2013_rmse, test2013_coff, test2013_spea = val(model, test2013_loader, device)
            pred2016, label2016, test2016_rmse, test2016_coff, test2016_spea = val(model, test2016_loader, device)
            pred2019, label2019, test2019_rmse, test2019_coff, test2019_spea = val(model, test2019_loader, device)
            predcsar, labelcsar, csar_rmse, csar_coff, csar_spea = val(model, csar_loader, device)
            predcasf2016, labelcasf2016, casf2016_rmse, casf2016_coff, casf2016_spea = val(model, casf2016_loader, device)

            datasets = [
                ('valid', predvalid, labelvalid),
                ('test2013', pred2013, label2013),
                ('test2016', pred2016, label2016),
                ('test2019', pred2019, label2019),
                ('csar', predcsar, labelcsar),
                ('casf2016', predcasf2016, labelcasf2016),
            ]

            new_row = {
                'Model': md.split('/')[-2] + " | " + md[-1],
                'Valid RMSE': valid_rmse,
                'Valid R': valid_coff,
                'Valid Spea': valid_spea,
                'Test2013 RMSE': test2013_rmse,
                'Test2013 R': test2013_coff,
                'Test2013 Spea': test2013_spea,
                'Test2016 RMSE': test2016_rmse,
                'Test2016 R': test2016_coff,
                'Test2016 Spea': test2016_spea,
                'Test2019 RMSE': test2019_rmse,
                'Test2019 R': test2019_coff,
                'Test2019 Spea': test2019_spea,
                'CSAR RMSE': csar_rmse,
                'CSAR R': csar_coff,
                'CSAR Spea': csar_spea,
                'CASF2016 RMSE': casf2016_rmse,
                'CASF2016 R': casf2016_coff,
                'CASF2016 Spea': casf2016_spea,
            }

            new_row_df = pd.DataFrame([new_row])
            results_df = pd.concat([results_df, new_row_df], ignore_index=True)

    metrics = ['Valid RMSE', 'Valid R', 'Valid Spea', 'Test2013 RMSE', 'Test2013 R', 'Test2013 Spea', 
               'Test2016 RMSE', 'Test2016 R', 'Test2016 Spea', 'Test2019 RMSE', 'Test2019 R', 'Test2019 Spea', 
               'CSAR RMSE', 'CSAR R', 'CSAR Spea', 'CASF2016 RMSE', 'CASF2016 R', 'CASF2016 Spea']
    mean_values = results_df[metrics].mean()
    std_values = results_df[metrics].std()
    mean_row = pd.Series(['Mean'] + list(mean_values), index=results_df.columns)
    std_row = pd.Series(['Std'] + list(std_values), index=results_df.columns)
    results_df = pd.concat([results_df, mean_row.to_frame().T, std_row.to_frame().T], ignore_index=True)
    results_df.to_csv(f'./result/CoHOTNet.csv', index=False)
    print(results_df)
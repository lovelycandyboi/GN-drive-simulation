import torch
from models.GCNConv import GCN
from torch_geometric.loader import DataLoader

### importing OGB
from ogb.graphproppred import PygGraphPropPredDataset, Evaluator

def eval(loader):
    model = GCN(ivp_num=32, PE_num=16, hidden_dim=100, edge_attr_depth=13)
    for step, batch in enumerate(loader):
        model.reset()
        model.run(batch)
        breakpoint()
        continue


dataset = PygGraphPropPredDataset(name = "ogbg-molhiv") #"mol_pcba" "mol_hiv"

split_idx = dataset.get_idx_split()
test_loader = DataLoader(dataset[split_idx["test"]], batch_size=1, shuffle=False, num_workers = 1)
eval(test_loader)

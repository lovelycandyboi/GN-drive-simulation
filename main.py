import argparse
import math
import torch
from models.GCN import GCN
from models.GIN import GIN
from models.GAT import GAT
from models.PNA import PNA
from ogb.graphproppred import PygGraphPropPredDataset
from torch_geometric.loader import DataLoader

def get_args():
    parser = argparse.ArgumentParser(description="Pipeline config via command line")

    parser.add_argument('--gnn',            type=str, default='gcn',         help='GNN model gcn, gin, gat, pna')
    parser.add_argument('--dataset',        type=str, default='ogbg-molhiv', help='Dataset ogbg-molhiv, ogbg-molpcba')

    #parser.add_argument('--ivp',            type=int, default=32,       help='Number of IVPs')
    #parser.add_argument('--SA_width',       type=int, default=32,       help='Width of SA')
    #parser.add_argument('--SA_depth',       type=int, default=32,       help='Depth of SA')
    parser.add_argument('--scatter_depth',  type=int, default=5,        help='Depth of scatter')
    parser.add_argument('--RT_num',         type=int, default=32,       help='number of RT')
    parser.add_argument('--RT_depth',       type=int, default=5,        help='Depth of RT')
    parser.add_argument('--hidden_dim',     type=int, default=100,      help='Hidden Dimension size')
    parser.add_argument('--vertex_att_dim', type=int, default=173,      help='Vertex attribute dim')
    parser.add_argument('--edge_att_dim',   type=int, default=13,       help='Edge attribute dim')
    parser.add_argument('--layers',         type=int, default=5,        help='Number of layers')

    parser.add_argument('--sum_pipe_depth',         type=int, default=1)
    parser.add_argument('--max_pipe_depth',         type=int, default=1)
    parser.add_argument('--min_pipe_depth',         type=int, default=1)
    parser.add_argument('--div_pipe_depth',         type=int, default=4)
    parser.add_argument('--mul_pipe_depth',         type=int, default=1)
    parser.add_argument('--sqrt_pipe_depth',        type=int, default=4)
    parser.add_argument('--exp_pipe_depth',         type=int, default=4)
    parser.add_argument('--relu_pipe_depth',        type=int, default=2)
    parser.add_argument('--leaky_relu_pipe_depth',  type=int, default=5)
    parser.add_argument('--gelu_pipe_depth',        type=int, default=4)
    parser.add_argument('--shift_pipe_depth',       type=int, default=1)
    parser.add_argument('--log_pipe_depth',         type=int, default=5)

    return parser.parse_args()

def get_dataset(dataset:str):
    dataset = PygGraphPropPredDataset(name = dataset) #"mol_pcba" "mol_hiv"
    split_idx = dataset.get_idx_split()
    test_loader = DataLoader(dataset[split_idx["test"]], batch_size=1, shuffle=False, num_workers = 1)
    return test_loader

def eval(loader, model):
    for step, batch in enumerate(loader):
        #model.reset()
        model.run(batch)
    model.print_avg_latency()

def main():
    args = get_args()
    gnn                 = args.gnn
    dataset             = args.dataset
    #ivp_num             = args.ivp
    #SA_width            = args.SA_width
    #SA_depth            = args.SA_depth
    scatter_depth       = args.scatter_depth
    RT_num              = args.RT_num
    RT_depth            = args.RT_depth
    hidden_dim          = args.hidden_dim
    layers              = args.layers
    vertex_attr_depth   = args.vertex_att_dim
    edge_attr_depth     = args.edge_att_dim
    sum_depth           = args.sum_pipe_depth
    max_depth           = args.max_pipe_depth
    min_depth           = args.min_pipe_depth
    div_depth           = args.div_pipe_depth
    mul_depth           = args.mul_pipe_depth
    sqrt_depth          = args.sqrt_pipe_depth
    exp_depth           = args.exp_pipe_depth
    leaky_relu_depth    = args.leaky_relu_pipe_depth
    relu_depth          = args.relu_pipe_depth
    gelu_depth          = args.gelu_pipe_depth
    shift_depth         = args.shift_pipe_depth
    log_depth           = args.log_pipe_depth



    if gnn == "gcn":
        model = GCN(scatter_depth = scatter_depth, RT_depth=RT_depth, RT_num=RT_num,
                hidden_dim = hidden_dim,  
                layers=layers, vertex_attr_depth = vertex_attr_depth, edge_attr_depth = edge_attr_depth, 
                sum = sum_depth, relu = relu_depth, mul = mul_depth, div=div_depth, sqrt=sqrt_depth)
    elif gnn == "gin":
        model = GIN(scatter_depth = scatter_depth, RT_depth=RT_depth, RT_num=RT_num,
                hidden_dim = hidden_dim,  
                layers=layers, vertex_attr_depth = vertex_attr_depth, edge_attr_depth = edge_attr_depth, 
                sum = sum_depth, relu = relu_depth, mul = mul_depth, div=div_depth, sqrt=sqrt_depth)
    elif gnn == "gat":
        model = GAT(scatter_depth = scatter_depth, RT_depth=RT_depth, RT_num=RT_num,
                hidden_dim = hidden_dim,  
                layers=layers, leaky_relu = leaky_relu_depth,
                sum = sum_depth, relu = relu_depth, mul = mul_depth, div=div_depth, sqrt=sqrt_depth, exp = exp_depth)
    elif gnn == "pna":
        model = PNA(scatter_depth = scatter_depth, RT_depth=RT_depth, RT_num=RT_num,
                hidden_dim = hidden_dim,  
                layers=layers, log= log_depth, max = max_depth, min = min_depth,
                sum = sum_depth, relu = relu_depth, mul = mul_depth, div=div_depth, sqrt=sqrt_depth)
    else:
        return

    """ 
    if gnn == "gcn":
        model = GCN(ivp_num=ivp_num, SA_width=SA_width, 
                SA_depth=SA_depth, hidden_dim = hidden_dim, W_dim=hidden_dim, 
                layers=layers, vertex_attr_depth = vertex_attr_depth, edge_attr_depth = edge_attr_depth, 
                sum = sum_depth, relu = relu_depth, mul = mul_depth, div=div_depth, sqrt=sqrt_depth)
    elif gnn == "gin":
        model = GIN(ivp_num=ivp_num, SA_width=SA_width, 
                SA_depth=SA_depth, hidden_dim = hidden_dim, W_dim=hidden_dim, 
                layers=layers, vertex_attr_depth = vertex_attr_depth, edge_attr_depth = edge_attr_depth, 
                sum = sum_depth, relu = relu_depth, mul = mul_depth, div=div_depth, sqrt=sqrt_depth)
    elif gnn == "gat":
        model = GAT(ivp_num=ivp_num, SA_width=SA_width, 
                SA_depth=SA_depth, hidden_dim = hidden_dim, W_dim=hidden_dim, 
                layers=layers, leaky_relu = leaky_relu_depth,
                sum = sum_depth, relu = relu_depth, mul = mul_depth, div=div_depth, sqrt=sqrt_depth)
    elif gnn == "pna":
        model = PNA(ivp_num=ivp_num, SA_width=SA_width, 
                SA_depth=SA_depth, hidden_dim = hidden_dim, W_dim=hidden_dim, 
                layers=layers, shift = shift_depth, log= log_depth,
                sum = sum_depth, relu = relu_depth, mul = mul_depth, div=div_depth, sqrt=sqrt_depth)
    else:
        return
    """
    test_loader = get_dataset(dataset = dataset)
    eval(loader = test_loader, model = model)

if __name__ == "__main__":
    main()

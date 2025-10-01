import argparse
import math
def gcn_naive_mol_hiv(
        embedding_dim:int = 100, 
        PE_num:int = 32, 
        ivp_num:int = 32, 
        edge_attr_dim:int = 13, 
        relu_depth:int = 1, 
        mul_depth:int = 2)->int:
    layer_num = 5
    node_num = 20
    return (math.ceil(embedding_dim/PE_num)*(PE_num + embedding_dim + PE_num + edge_attr_dim) + ivp_num + relu_depth + mul_depth)*layer_num + node_num

def gin_naive_mol_hiv(
        embedding_dim:int = 100, 
        PE_num:int = 32, 
        ivp_num:int = 32, 
        edge_attr_dim:int = 13, 
        relu_depth:int = 1, 
        mul_depth:int = 2, 
        sum_depth:int = 1, 
        sqrt_depth:int = 4, 
        div_depth:int = 4)->int:
    layer_num = 5
    node_num = 20
    a = math.ceil(embedding_dim/PE_num)*(edge_attr_dim+PE_num) + ivp_num + relu_depth + mul_depth + 1
    b = math.ceil((2*embedding_dim)/PE_num)*(embedding_dim+PE_num)  + 3*sum_depth + mul_depth + div_depth + sqrt_depth
    c = math.ceil(embedding_dim/PE_num)*(2*embedding_dim+PE_num)

    return (a+b+c)*layer_num + node_num

def gat_naive_mol_hiv(
        embedding_dim:int = 16, 
        PE_num:int = 32, 
        ivp_num:int = 32, 
        edge_attr_dim:int = 13, 
        relu_depth:int = 1, 
        mul_depth:int = 2, 
        sum_depth:int = 1,
        leaky_relu_depth:int = 4,
        div_depth:int = 4)->int:
    head_num = 4
    layer_num = 5
    node_num = 20
    neighbor_num = 4
    result = (2*(embedding_dim + PE_num + PE_num + 2*(1+ivp_num) + sum_depth + leaky_relu_depth + sum_depth + 2*(neighbor_num + div_depth + mul_depth) + 2*(neighbor_num+relu_depth)) 
            - (embedding_dim + PE_num + PE_num + 4) + (PE_num + head_num*embedding_dim))*layer_num + node_num

    return result
def get_args():
    parser = argparse.ArgumentParser(description="Pipeline config via command line")

    parser.add_argument('--ivp', type=int, default=32, help='Number of IVPs')
    parser.add_argument('--PE', type=int, default=32, help='Number of PEs')
    parser.add_argument('--dim', type=int, default=100, help='Dimension size')

    parser.add_argument('--sum_pipe_depth', type=int, default=1)
    parser.add_argument('--max_pipe_depth', type=int, default=1)
    parser.add_argument('--min_pipe_depth', type=int, default=1)
    parser.add_argument('--div_pipe_depth', type=int, default=4)
    parser.add_argument('--mul_pipe_depth', type=int, default=2)
    parser.add_argument('--sqrt_pipe_depth', type=int, default=4)
    parser.add_argument('--exp_pipe_depth', type=int, default=4)
    parser.add_argument('--relu_pipe_depth', type=int, default=2)
    parser.add_argument('--gelu_pipe_depth', type=int, default=4)

    return parser.parse_args()

if __name__ == "__main__":
    args = get_args()

    print(f"IVP = {args.ivp}")
    print(f"dim = {args.dim}")
    print(f"sum_pipe_depth = {args.sum_pipe_depth}")
    print(f"relu_pipe_depth = {args.relu_pipe_depth}")

    ivp_num = args.ivp
    PE_num = args.PE
    embedding_dim = args.dim
    sum_depth = args.sum_pipe_depth
    max_depth = args.max_pipe_depth
    min_depth = args.min_pipe_depth
    div_depth = args.div_pipe_depth
    mul_depth = args.mul_pipe_depth
    sqrt_depth = args.sqrt_pipe_depth
    exp_depth = args.exp_pipe_depth
    relu_depth = args.relu_pipe_depth
    gelu_depth = args.gelu_pipe_depth
    edge_attr_dim = 13
    print("GCN_naive_cycle_cnt")
    print(gcn_naive_mol_hiv(embedding_dim, PE_num, ivp_num, edge_attr_dim, relu_depth, mul_depth)*(10**-6),"ms")    
    print("GIN_naive_cycle_cnt")
    print(gin_naive_mol_hiv(embedding_dim, PE_num, ivp_num, edge_attr_dim, relu_depth, mul_depth)*(10**-6),"ms")
    print("GAT_naive_cycle_cnt")
    print(gat_naive_mol_hiv(embedding_dim, PE_num, ivp_num, edge_attr_dim, relu_depth, mul_depth)*(10**-6),"ms")

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import sys
from model_stignf import NonLinearAdaptiveGraph   # STIGNF's non-linear adaptive graph (Eq. 5-6)


class nconv(nn.Module):
    def __init__(self):
        super(nconv,self).__init__()

    def forward(self,x, A):
        x = torch.einsum('ncvl,vw->ncwl',(x,A))
        return x.contiguous()

class linear(nn.Module):
    def __init__(self,c_in,c_out):
        super(linear,self).__init__()
        self.mlp = torch.nn.Conv2d(c_in, c_out, kernel_size=(1, 1), padding=(0,0), stride=(1,1), bias=True)

    def forward(self,x):
        return self.mlp(x)

class gcn(nn.Module):
    def __init__(self,c_in,c_out,dropout,support_len=3,order=2):
        super(gcn,self).__init__()
        self.nconv = nconv()
        c_in = (order*support_len+1)*c_in
        self.mlp = linear(c_in,c_out)
        self.dropout = dropout
        self.order = order

    def forward(self,x,support):
        out = [x]
        for a in support:
            x1 = self.nconv(x,a)
            out.append(x1)
            for k in range(2, self.order + 1):
                x2 = self.nconv(x1,a)
                out.append(x2)
                x1 = x2

        h = torch.cat(out,dim=1)
        h = self.mlp(h)
        h = F.dropout(h, self.dropout, training=self.training)
        return h


class batched_nconv(nn.Module):
    """nconv for a per-sample adjacency (B, N, N). Same A^T X convention as nconv."""
    def __init__(self):
        super(batched_nconv, self).__init__()

    def forward(self, x, A):
        # x: (B, C, N, L)   A: (B, N, N)
        x = torch.einsum('bcvl,bvw->bcwl', (x, A))
        return x.contiguous()


class batched_gcn(nn.Module):
    """Diffusion graph convolution over per-sample supports.
    Same structure and parameter shapes as gcn: order-K diffusion over every
    support, concatenated with the input, then a 1x1 convolution."""
    def __init__(self, c_in, c_out, dropout, support_len=2, order=2):
        super(batched_gcn, self).__init__()
        self.nconv = batched_nconv()
        c_in = (order * support_len + 1) * c_in
        self.mlp = linear(c_in, c_out)
        self.dropout = dropout
        self.order = order

    def forward(self, x, support):
        out = [x]
        for a in support:
            x1 = self.nconv(x, a)
            out.append(x1)
            for k in range(2, self.order + 1):
                x2 = self.nconv(x1, a)
                out.append(x2)
                x1 = x2
        h = torch.cat(out, dim=1)
        h = self.mlp(h)
        h = F.dropout(h, self.dropout, training=self.training)
        return h


class DynamicGraphGenerator(nn.Module):
    """Input-conditioned hypernetwork g_phi (Section III-B, item 5).

    Node features I = [time-averaged window speed, time-averaged time of day,
    time-averaged first-layer TCN output]  ->  2-step diffusion graph
    convolution over the prior graph (A_dist for `dyn`, I_N for `dynnp`)
    ->  DF (B, N, emb)  ->  A_dyn = softmax(ReLU((DF*E_src)(DF*E_tgt)^T)).
    One (B, N, N) matrix per input window, shared by every backbone layer.
    """
    def __init__(self, num_nodes, hidden_dim, emb_dim, dropout, prior_len, device, order=2):
        super(DynamicGraphGenerator, self).__init__()
        self.static_gconv = gcn(2 + hidden_dim, emb_dim, dropout, support_len=prior_len, order=order)
        self.E_src = nn.Parameter(torch.randn(num_nodes, emb_dim).to(device), requires_grad=True)
        self.E_tgt = nn.Parameter(torch.randn(num_nodes, emb_dim).to(device), requires_grad=True)

    def forward(self, X_raw, H_layer1, prior):
        V_agg = X_raw[:, 0:1, :, :].mean(dim=-1)       # (B, 1, N) mean speed of the window
        T_agg = X_raw[:, 1:2, :, :].mean(dim=-1)       # (B, 1, N) mean time of day
        H_proxy = H_layer1.mean(dim=-1)                # (B, C, N) mean first-layer TCN features
        I = torch.cat([V_agg, T_agg, H_proxy], dim=1).unsqueeze(-1)   # (B, 2+C, N, 1)
        DF = self.static_gconv(I, prior)               # (B, emb, N, 1)
        DF = DF.squeeze(-1).permute(0, 2, 1)           # (B, N, emb)
        E_src_dyn = DF * self.E_src.unsqueeze(0)
        E_tgt_dyn = DF * self.E_tgt.unsqueeze(0)
        return F.softmax(F.relu(torch.bmm(E_src_dyn, E_tgt_dyn.transpose(1, 2))), dim=-1)   # (B, N, N)


def backward_transition(A):
    """P_b = A^T / rowsum(A^T) (Eq. 7). Works for (N, N) and (B, N, N)."""
    At = A.transpose(-1, -2)
    return At / At.sum(dim=-1, keepdim=True)


class gwnet(nn.Module):
    def __init__(self, device, num_nodes, dropout=0.3, supports=None, gcn_bool=True, addaptadj=True, aptinit=None, in_dim=2,out_dim=12,residual_channels=32,dilation_channels=32,skip_channels=256,end_channels=512,kernel_size=2,blocks=4,layers=2,dual_adaptive=False,adptype='linear',dynamicadj=False,dyn_emb_dim=10,input_len=12):
        super(gwnet, self).__init__()
        self.dropout = dropout
        self.blocks = blocks
        self.layers = layers
        self.gcn_bool = gcn_bool
        self.addaptadj = addaptadj
        # dual_adaptive: use the adaptive matrix A as P_f and A^T/rowsum(A^T) as P_b
        # (Eq. 7), so A_lin has two transition matrices like the other variants.
        self.dual_adaptive = dual_adaptive
        n_adp = 2 if dual_adaptive else 1
        # adptype: 'linear' = Graph WaveNet softmax(ReLU(E1 E2^T)) (A_lin);
        #          'nonlinear' = STIGNF softmax(ReLU(tanh(V1 A1) tanh(V2 A2)^T)) (A_nl).
        self.adptype = adptype
        # dynamicadj: the main graph layers use ONLY the input-conditioned graph
        # [A_dyn, A_dyn^T/rowsum] (A_dyn). The loaded supports (A_dist or I_N)
        # are used only inside the hypernetwork as its prior graph.
        self.dynamicadj = dynamicadj
        self.input_len = input_len
        if dynamicadj:
            if supports is None or not gcn_bool or addaptadj:
                raise ValueError('dynamicadj needs gcn_bool, a prior graph in supports, and no addaptadj')
            self.prior = supports
            supports = None

        self.filter_convs = nn.ModuleList()
        self.gate_convs = nn.ModuleList()
        self.residual_convs = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        self.bn = nn.ModuleList()
        self.gconv = nn.ModuleList()

        self.start_conv = nn.Conv2d(in_channels=in_dim,
                                    out_channels=residual_channels,
                                    kernel_size=(1,1))
        self.supports = supports

        receptive_field = 1

        self.supports_len = 0
        if supports is not None:
            self.supports_len += len(supports)

        if gcn_bool and addaptadj:
            if adptype == 'nonlinear':
                if supports is None:
                    self.supports = []
                if aptinit is None:
                    self.adp_graph = NonLinearAdaptiveGraph(num_nodes, 10)
                else:
                    m_, p_, n_ = torch.svd(aptinit)
                    self.adp_graph = NonLinearAdaptiveGraph(
                        num_nodes, 10,
                        init_v1=torch.mm(m_[:, :10], torch.diag(p_[:10] ** 0.5)),
                        init_v2=torch.mm(n_[:, :10], torch.diag(p_[:10] ** 0.5)))
                self.adp_graph.to(device)
                self.supports_len += n_adp
            elif aptinit is None:
                if supports is None:
                    self.supports = []
                self.nodevec1 = nn.Parameter(torch.randn(num_nodes, 10).to(device), requires_grad=True).to(device)
                self.nodevec2 = nn.Parameter(torch.randn(10, num_nodes).to(device), requires_grad=True).to(device)
                self.supports_len += n_adp
            else:
                if supports is None:
                    self.supports = []
                m, p, n = torch.svd(aptinit)
                initemb1 = torch.mm(m[:, :10], torch.diag(p[:10] ** 0.5))
                initemb2 = torch.mm(torch.diag(p[:10] ** 0.5), n[:, :10].t())
                self.nodevec1 = nn.Parameter(initemb1, requires_grad=True).to(device)
                self.nodevec2 = nn.Parameter(initemb2, requires_grad=True).to(device)
                self.supports_len += n_adp

        if dynamicadj:
            # main graph layers get two per-sample matrices: A_dyn and its backward transition
            self.supports_len += 2
            self.dyn_graph_gen = DynamicGraphGenerator(num_nodes, dilation_channels, dyn_emb_dim,
                                                       dropout, len(self.prior), device)

        for b in range(blocks):
            additional_scope = kernel_size - 1
            new_dilation = 1
            for i in range(layers):
                # dilated convolutions
                self.filter_convs.append(nn.Conv2d(in_channels=residual_channels,
                                                   out_channels=dilation_channels,
                                                   kernel_size=(1,kernel_size),dilation=new_dilation))

                self.gate_convs.append(nn.Conv2d(in_channels=residual_channels,
                                                 out_channels=dilation_channels,
                                                 kernel_size=(1, kernel_size), dilation=new_dilation))

                # 1x1 convolution for residual connection
                self.residual_convs.append(nn.Conv2d(in_channels=dilation_channels,
                                                     out_channels=residual_channels,
                                                     kernel_size=(1, 1)))

                # 1x1 convolution for skip connection
                self.skip_convs.append(nn.Conv2d(in_channels=dilation_channels,
                                                 out_channels=skip_channels,
                                                 kernel_size=(1, 1)))
                self.bn.append(nn.BatchNorm2d(residual_channels))
                new_dilation *=2
                receptive_field += additional_scope
                additional_scope *= 2
                if self.gcn_bool and self.dynamicadj:
                    self.gconv.append(batched_gcn(dilation_channels,residual_channels,dropout,support_len=self.supports_len))
                elif self.gcn_bool:
                    self.gconv.append(gcn(dilation_channels,residual_channels,dropout,support_len=self.supports_len))



        self.end_conv_1 = nn.Conv2d(in_channels=skip_channels,
                                  out_channels=end_channels,
                                  kernel_size=(1,1),
                                  bias=True)

        self.end_conv_2 = nn.Conv2d(in_channels=end_channels,
                                    out_channels=out_dim,
                                    kernel_size=(1,1),
                                    bias=True)

        self.receptive_field = receptive_field



    def forward(self, input):
        in_len = input.size(3)
        if in_len<self.receptive_field:
            x = nn.functional.pad(input,(self.receptive_field-in_len,0,0,0))
        else:
            x = input
        x_raw = x[:, :, :, -self.input_len:]   # the real input window (no padding), for the hypernetwork
        x = self.start_conv(x)
        skip = 0

        # calculate the current adaptive adj matrix once per iteration
        new_supports = None
        if self.gcn_bool and self.addaptadj and self.supports is not None:
            if self.adptype == 'nonlinear':
                adp = self.adp_graph()                                      # A_nl (Eq. 6)
            else:
                adp = F.softmax(F.relu(torch.mm(self.nodevec1, self.nodevec2)), dim=1)   # A_lin
            if self.dual_adaptive:
                adp_t = adp.t()
                adp_b = adp_t / adp_t.sum(dim=1, keepdim=True)   # A^T / rowsum(A^T)
                new_supports = self.supports + [adp, adp_b]
            else:
                new_supports = self.supports + [adp]

        # WaveNet layers
        for i in range(self.blocks * self.layers):

            #            |----------------------------------------|     *residual*
            #            |                                        |
            #            |    |-- conv -- tanh --|                |
            # -> dilate -|----|                  * ----|-- 1x1 -- + -->	*input*
            #                 |-- conv -- sigm --|     |
            #                                         1x1
            #                                          |
            # ---------------------------------------> + ------------->	*skip*

            #(dilation, init_dilation) = self.dilations[i]

            #residual = dilation_func(x, dilation, init_dilation, i)
            residual = x
            # dilated convolution
            filter = self.filter_convs[i](residual)
            filter = torch.tanh(filter)
            gate = self.gate_convs[i](residual)
            gate = torch.sigmoid(gate)
            x = filter * gate

            # input-conditioned graph, built once from layer 0's TCN output and shared by all layers
            if self.dynamicadj and i == 0:
                a_dyn = self.dyn_graph_gen(x_raw, x, self.prior)              # (B, N, N)
                dyn_supports = [a_dyn, backward_transition(a_dyn)]

            # parametrized skip connection

            s = x
            s = self.skip_convs[i](s)
            try:
                skip = skip[:, :, :,  -s.size(3):]
            except:
                skip = 0
            skip = s + skip


            if self.gcn_bool and self.dynamicadj:
                x = self.gconv[i](x, dyn_supports)
            elif self.gcn_bool and self.supports is not None:
                if self.addaptadj:
                    x = self.gconv[i](x, new_supports)
                else:
                    x = self.gconv[i](x,self.supports)
            else:
                x = self.residual_convs[i](x)

            x = x + residual[:, :, :, -x.size(3):]


            x = self.bn[i](x)

        x = F.relu(skip)
        x = F.relu(self.end_conv_1(x))
        x = self.end_conv_2(x)
        return x






import torch.optim as optim
from model import *
from model_stignf import STIGNF   # full STIGNF model (outside reference)
import util


def build_model(model_type, device, num_nodes, dropout, supports, gcn_bool, addaptadj, aptinit,
                in_dim, seq_length, nhid, dual_adaptive=False, adptype='linear', dynamicadj=False,
                stignf_kwargs=None):
    """One place that builds either model, so train.py always gets the architecture it asked for."""
    if model_type == 'stignf':
        return STIGNF(num_nodes=num_nodes, out_len=seq_length, dropout=dropout, **(stignf_kwargs or {}))
    if model_type != 'gwnet':
        raise ValueError("model_type must be 'gwnet' or 'stignf'")
    return gwnet(device, num_nodes, dropout, supports=supports, gcn_bool=gcn_bool, addaptadj=addaptadj,
                 aptinit=aptinit, in_dim=in_dim, out_dim=seq_length, residual_channels=nhid,
                 dilation_channels=nhid, skip_channels=nhid * 8, end_channels=nhid * 16,
                 dual_adaptive=dual_adaptive, adptype=adptype, dynamicadj=dynamicadj, input_len=seq_length)


class trainer():
    def __init__(self, scaler, in_dim, seq_length, num_nodes, nhid , dropout, lrate, wdecay, device, supports, gcn_bool, addaptadj, aptinit, dual_adaptive=False,
                 adptype='linear', dynamicadj=False, model_type='gwnet', stignf_kwargs=None, optimizer='adam'):
        self.model_type = model_type
        self.model = build_model(model_type, device, num_nodes, dropout, supports, gcn_bool, addaptadj, aptinit,
                                 in_dim, seq_length, nhid, dual_adaptive=dual_adaptive, adptype=adptype,
                                 dynamicadj=dynamicadj, stignf_kwargs=stignf_kwargs)
        self.model.to(device)
        # Graph WaveNet variants: Adam. STIGNF (its paper's recipe): AdamW.
        if optimizer == 'adamw':
            self.optimizer = optim.AdamW(self.model.parameters(), lr=lrate, weight_decay=wdecay)
        else:
            self.optimizer = optim.Adam(self.model.parameters(), lr=lrate, weight_decay=wdecay)
        self.loss = util.masked_mae
        self.scaler = scaler
        self.clip = 5

    def predict(self, input, ycov=None):
        """One forward call for both models.
        Graph WaveNet: pad one step on the left of the time axis (as before); ycov unused.
        STIGNF: no padding; ycov = calendar features of the FUTURE steps (never their speeds)."""
        if self.model_type == 'stignf':
            return self.model(input, ycov)
        input = nn.functional.pad(input,(1,0,0,0))
        return self.model(input)

    def train(self, input, real_val, ycov=None):
        self.model.train()
        self.optimizer.zero_grad()
        output = self.predict(input, ycov)
        output = output.transpose(1,3)
        #output = [batch_size,12,num_nodes,1]
        real = torch.unsqueeze(real_val,dim=1)
        predict = self.scaler.inverse_transform(output)

        loss = self.loss(predict, real, 0.0)
        loss.backward()
        if self.clip is not None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
        self.optimizer.step()
        mape = util.masked_mape(predict,real,0.0).item()
        rmse = util.masked_rmse(predict,real,0.0).item()
        return loss.item(),mape,rmse

    def eval(self, input, real_val, ycov=None):
        self.model.eval()
        with torch.no_grad():   # validation needs no gradients (same results, less memory/time)
            output = self.predict(input, ycov)
        output = output.transpose(1,3)
        #output = [batch_size,12,num_nodes,1]
        real = torch.unsqueeze(real_val,dim=1)
        predict = self.scaler.inverse_transform(output)
        loss = self.loss(predict, real, 0.0)
        mape = util.masked_mape(predict,real,0.0).item()
        rmse = util.masked_rmse(predict,real,0.0).item()
        return loss.item(),mape,rmse

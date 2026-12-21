
from typing import Dict, List
import torch
import torch.nn as nn

from transformers import AutoModelForCausalLM, AutoTokenizer
from kronfluence.task import Task



class AttributionTask(Task):
    def compute_train_loss(self, batch: NotImplemented, model: nn.Module, sample: False,) -> torch.Tensor:
        '''Copy or call the train loss for the DPO model'''
        pass

    def compute_measurement(self, batch, model):
        '''Differentiable measure: DPO loss between introspective and non introspective responses''' 
        pass

    def get_influence_tracked_modules(self):
        # Need to list the layers that we're tracking, not sure how for my model yet
        pass

    def get_attention_mask(self, batch):
        # Dont know if i need this
        pass
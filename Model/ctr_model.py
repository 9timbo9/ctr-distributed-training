import torch
import torch.nn as nn

class WideAndDeep(nn.Module):
    def __init__(self, embedding_sizes, num_numerical):
        super().__init__()
        self.embeddings = nn.ModuleList([
            nn.Embedding(num_embeddings, embed_dim)
            for num_embeddings, embed_dim in embedding_sizes
        ])
        
        embed_output_size = sum(embed_dim for _, embed_dim in embedding_sizes)
        self.deep = nn.Sequential(
        nn.Linear(embed_output_size + num_numerical, 64),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(64, 16),
        nn.ReLU(),
        nn.Linear(16, 1)
    )


        
        self.output = nn.Sigmoid()

    def forward(self, x_cat, x_num):
        x_embed = [embed(x_cat[:, i]) for i, embed in enumerate(self.embeddings)]
        x_embed = torch.cat(x_embed, dim=1)
        x = torch.cat([x_embed, x_num], dim=1)
        x = self.deep(x)
        return self.output(x)

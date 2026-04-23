# Model evolution/optimization
import torch
from .config import DEVICE, Z_DIM


class LatentGA:
    """Genetic algorithm over z-vectors for a fixed class.
    User rates each offspring; top-k become parents for the next gen."""

    def __init__(self, G, class_idx: int, population: int = 16,
                 z_dim: int = Z_DIM, mutation_sigma: float = 0.15,
                 elite_k: int = 4, device=DEVICE):
        self.G = G.eval()
        self.class_idx = class_idx
        self.population = population
        self.z_dim = z_dim
        self.sigma = mutation_sigma
        self.elite_k = elite_k
        self.device = device
        self.generation = 0
        self.z = None
        self.seed()

    def seed(self):
        self.z = torch.randn(self.population, self.z_dim, device=self.device)
        self.generation = 0

    @torch.no_grad()
    def decode(self):
        labels = torch.full((self.population,), self.class_idx,
                            dtype=torch.long, device=self.device)
        return self.G(self.z, labels).cpu()

    def step(self, scores):
        assert len(scores) == self.population
        s = torch.tensor(scores, dtype=torch.float32, device=self.device)
        # top-k parents
        k = min(self.elite_k, self.population)
        top_idx = torch.topk(s, k).indices
        parents = self.z[top_idx]

        children = [parents.clone()]  # elitism: keep parents
        needed = self.population - parents.size(0)
        for _ in range(needed):
            i, j = torch.randint(0, k, (2,))
            mask = (torch.rand(self.z_dim, device=self.device) < 0.5).float()
            child = mask * parents[i] + (1 - mask) * parents[j]
            child = child + self.sigma * torch.randn_like(child)
            children.append(child.unsqueeze(0))

        self.z = torch.cat(children, dim=0)[: self.population]
        self.generation += 1
        return self.generation
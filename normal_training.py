import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class PrunableLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.01)
        self.bias = nn.Parameter(torch.zeros(out_features))
        self.gate_scores = nn.Parameter(torch.ones(out_features, in_features) * -1)
        self.temperature = 1.0

    def forward(self, x):
        gates = torch.sigmoid(self.gate_scores / self.temperature)
        pruned_weights = self.weight * gates
        return F.linear(x, pruned_weights, self.bias)

class PrunableConvNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.flatten = nn.Flatten()
        self.fc1 = PrunableLinear(64*8*8, 128)
        self.fc2 = PrunableLinear(128, 10)

    def forward(self, x):
        x = self.conv(x)
        x = self.flatten(x)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

def compute_sparsity_loss(model):
    loss = 0
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = torch.sigmoid(module.gate_scores / module.temperature)
            loss += gates.sum()
    return loss

def evaluate(model, testloader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in testloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return 100 * correct / total

def main():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    trainloader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(trainset, range(5000)),
        batch_size=64,
        shuffle=True
    )

    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    testloader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(testset, range(1000)),
        batch_size=64,
        shuffle=False
    )

    lambdas = [1e-5, 5e-5, 1e-4]
    epochs = 10
    histories = {}

    for lam in lambdas:
        print("\n" + "="*50)
        print(f"Training with lambda = {lam}")
        print("="*50)

        model = PrunableConvNet().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        accuracies = []

        for epoch in range(epochs):
            model.train()
            total_loss = 0
            num_batches = 0

            lambda_val = lam * min(1.0, epoch / (epochs * 0.7))
            temp = max(0.5, 5 * (0.95 ** epoch))

            for m in model.modules():
                if isinstance(m, PrunableLinear):
                    m.temperature = temp

            for images, labels in trainloader:
                images, labels = images.to(device), labels.to(device)

                optimizer.zero_grad()

                outputs = model(images)
                ce_loss = F.cross_entropy(outputs, labels)
                sparsity_loss = compute_sparsity_loss(model)

                loss = ce_loss + lambda_val * sparsity_loss

                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                num_batches += 1

            avg_loss = total_loss / num_batches
            acc = evaluate(model, testloader)
            accuracies.append(acc)

            print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f} | Acc: {acc:.2f}%")

        
        histories[lam] = accuracies
        print(f"\nFinal Result for lambda = {lam}")
        print(f"Accuracy: {acc:.2f}%")

    
    plt.figure(figsize=(10, 6))
    for lam in lambdas:
        plt.plot(range(1, epochs + 1), histories[lam], marker='o', label=f'λ={lam}')
    
    plt.xlabel('Epoch')
    plt.ylabel('Test Accuracy (%)')
    plt.title('Accuracy Comparison Across Lambda Values')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('comparison_report.png', dpi=300)
    print("\nComparison plot saved as 'comparison_report.png'")

if __name__ == "__main__":
    main()
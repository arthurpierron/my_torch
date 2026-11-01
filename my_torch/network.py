class Network:
    def __init__(self, layers, loss):
        self.layers = layers
        self.loss = loss

    def forward(self, inputs):
        for layer in self.layers:
            inputs = layer.forward(inputs)
        return inputs

    def backward(self):
        grad = self.loss.backward()
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def compute_loss(self, inputs, targets):
        return self.loss.forward(self.forward(inputs), targets)

    def predict_proba(self, inputs):
        return self.loss.activate(self.forward(inputs))

    def predict(self, inputs):
        return self.predict_proba(inputs).argmax(axis=1)

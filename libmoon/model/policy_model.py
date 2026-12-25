from numbers import Integral

import torch
import torch.nn as nn

class Policy(nn.Module):
    def __init__(self, state_space, action_space):
        super(Policy, self).__init__()
        # The legacy environment passes its specs; callers may also supply
        # integer feature/action counts. nn.Linear needs the resolved counts.
        if isinstance(state_space, (list, tuple)):
            if not state_space or any(len(spec) != 3 or isinstance(spec[1], bool)
                    or not isinstance(spec[1], Integral) or spec[1] < 1 for spec in state_space):
                raise ValueError('Expected state dimensions or a nonempty state specification')
            state_space = sum(spec[1] for spec in state_space)
        if isinstance(action_space, (list, tuple)):
            if (len(action_space) != 3 or action_space[0] != 'discrete' or action_space[1] != 1
                    or len(action_space[2]) != 2 or action_space[2][0] != 0):
                raise ValueError('Expected a zero-based discrete action specification')
            action_space = action_space[2][1]
        if any(isinstance(value, bool) or not isinstance(value, Integral) or value < 1
               for value in (state_space, action_space)):
            raise ValueError('State and action dimensions must be positive integers')
        self.state_space = int(state_space)
        self.action_space = int(action_space)
        self.action_range = [0, self.action_space]

        # Define a simple neural network for policy estimation
        self.base_model = nn.Sequential(
            nn.Linear(self.state_space, 60),  # Input layer
            nn.ReLU(),  # Activation function
            nn.Linear(60, 25),  # Hidden layer
            nn.ReLU(),  # Activation function
            nn.Linear(25, self.action_space)  # Output layer (number of actions)
        )

    def forward(self, state, stochastic=True):
        # Pass the state through the network
        logits = self.base_model(state)

        # Convert logits to probabilities using a softmax function
        probabilities = torch.softmax(logits, dim=-1)
        if stochastic:
            # Sample an action according to the action probabilities
            action = torch.multinomial(probabilities, num_samples=1)
        else:
            # Select the action with the highest probability
            action = torch.argmax(probabilities, dim=-1)

        return action


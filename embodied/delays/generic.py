from abc import abstractmethod
import matplotlib.pyplot as plt

class AbstractDelayGenerator:

    @abstractmethod
    def generate(self, obs=None):
        raise NotImplementedError('Returns: int')
    
    @property
    @abstractmethod
    def maximum_delay(self):
        raise NotImplementedError('Returns: int')
    


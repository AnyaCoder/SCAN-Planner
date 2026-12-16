"""Request deduplication for the mission control topic."""

from collections import OrderedDict


class CommandLedger:
    def __init__(self, capacity=1024):
        self.capacity = capacity
        self.results = OrderedDict()

    def get(self, request_id):
        return self.results.get(request_id)

    def remember(self, request_id, result):
        if request_id:
            self.results[request_id] = dict(result)
            if len(self.results) > self.capacity:
                self.results.popitem(last=False)

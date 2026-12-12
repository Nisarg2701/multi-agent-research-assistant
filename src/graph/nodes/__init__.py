"""One module per graph step.

A node takes the current state and returns only the keys it wants to change.
It never calls the next node; graph.py decides what runs next.
"""

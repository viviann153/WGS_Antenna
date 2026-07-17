from pso_optimizer import ParticleSwarmOptimizer

optimizer = ParticleSwarmOptimizer(
    lower_bounds=[0,0,0],
    upper_bounds=[1,1,1],
    n_particles=4,
)

print("Initial particles:")
print(optimizer.ask())

scores = [5,2,8,4]

optimizer.tell(scores)

print()
print("Next particles:")
print(optimizer.ask())

print()
print("Best:")
print(optimizer.best())
# %% [markdown]
# .. index:: Grid construction; Level grid views
#
# # `LevelGridView` examples
#
# We show how to setup views for the individual levels of a hierarchic
# grid. Level zero is always the macro grid, i.e., the grid first
# constructed before refinement. The `maxLevel` attribute provides the
# number of levels in the full hierarchy. We show level views for a
# bisection and a quartering grid - not that the `maxLevel` is twice as
# large for the bisection refinement:

# %% {"verification": ("levels","equality")}
from dune.grid import cartesianDomain
from dune.alugrid import aluConformGrid, aluSimplexGrid
domain = cartesianDomain([0,0],[1,1],[1,1])

# first construct a grid using quartering as refinement strategy
aluView = aluSimplexGrid(domain)
hGrid = aluView.hierarchicalGrid
hGrid.globalRefine(5)
for level in range(hGrid.maxLevel):
    print("level:",level, "number of elements:",hGrid.levelView(level).size(0))

# now construct a grid using bisection as refinement strategy
aluView = aluConformGrid(domain)
hGrid = aluView.hierarchicalGrid
hGrid.globalRefine(10)
for level in range(hGrid.maxLevel):
    print("level:",level, "number of elements:",hGrid.levelView(level).size(0))

import streamlit as st
import pandas as pd
import heapq
from pathlib import Path

# ------------------------------------------------------------------
# Page config (must be the first Streamlit call)
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Intelligent Travel Route Planner",
    page_icon="🗺️",
    layout="centered"
)

# Load dataset
BASE_DIR = Path(__file__).resolve().parent
CANDIDATE_FILES = [
    "Indian_Cities_Distance.csv",
    "indian-cities-dataset.csv",
]

CSV_PATH = next((BASE_DIR / f for f in CANDIDATE_FILES if (BASE_DIR / f).exists()), None)

if CSV_PATH is None:
    st.error(f"Dataset not found in: {BASE_DIR}")
    st.info(f"Expected one of: {', '.join(CANDIDATE_FILES)}")
    st.stop()

df = pd.read_csv(CSV_PATH)

# Create additional features
df["Travel_Time"] = df["Distance"] / 60
df["Travel_Cost"] = df["Distance"] * 15


# ------------------------------------------------------------------
# Graph class
# ------------------------------------------------------------------
class TravelGraph:

    def __init__(self):
        self.adjacency_list = {}

    def add_city(self, city):
        if city not in self.adjacency_list:
            self.adjacency_list[city] = {}

    def add_edge(self, origin, destination, distance, time, cost):
        self.add_city(origin)
        self.add_city(destination)

        self.adjacency_list[origin][destination] = {
            "distance": distance,
            "time": time,
            "cost": cost
        }

        self.adjacency_list[destination][origin] = {
            "distance": distance,
            "time": time,
            "cost": cost
        }

    def get_neighbours(self, city):
        return self.adjacency_list.get(city, {})

    def get_cities(self):
        return list(self.adjacency_list.keys())


# Build graph
graph = TravelGraph()

for _, row in df.iterrows():
    graph.add_edge(
        row["Origin"],
        row["Destination"],
        row["Distance"],
        row["Travel_Time"],
        row["Travel_Cost"]
    )


# ------------------------------------------------------------------
# Preference manager
# ------------------------------------------------------------------
class PreferenceManager:

    def get_metric(self, preference):
        mapping = {
            "Shortest": "distance",
            "Fastest": "time",
            "Cheapest": "cost"
        }
        return mapping[preference]


# ------------------------------------------------------------------
# Route planner
# ------------------------------------------------------------------
class RoutePlanner:

    def __init__(self, graph):
        self.graph = graph

    def dijkstra(self, start, end, preference):
        metric = PreferenceManager().get_metric(preference)

        distances = {city: float("inf") for city in self.graph.get_cities()}
        previous = {city: None for city in self.graph.get_cities()}

        distances[start] = 0
        queue = [(0, start)]

        while queue:
            current_distance, current_city = heapq.heappop(queue)

            if current_city == end:
                break

            for neighbour, attributes in self.graph.get_neighbours(current_city).items():
                weight = attributes[metric]
                new_distance = current_distance + weight

                if new_distance < distances[neighbour]:
                    distances[neighbour] = new_distance
                    previous[neighbour] = current_city
                    heapq.heappush(queue, (new_distance, neighbour))

        return distances, previous


def reconstruct_route(previous, start, end):
    route = []
    current = end

    while current is not None:
        route.append(current)
        current = previous[current]

    route.reverse()

    # If the route doesn't actually start at `start`, no path exists
    if not route or route[0] != start:
        return []

    return route


def compute_route_totals(graph, route):
    """Sum actual distance, time, and cost along the reconstructed route."""
    total_distance = 0.0
    total_time = 0.0
    total_cost = 0.0

    for a, b in zip(route, route[1:]):
        edge = graph.get_neighbours(a).get(b)
        if edge is None:
            return None
        total_distance += edge["distance"]
        total_time += edge["time"]
        total_cost += edge["cost"]

    return {
        "distance": total_distance,
        "time": total_time,
        "cost": total_cost
    }


planner = RoutePlanner(graph)

# ------------------------------------------------------------------
# Streamlit UI
# ------------------------------------------------------------------
st.title("🗺️ Intelligent Travel Route Planner")
st.markdown(
    "Find the optimal route between Indian cities using an "
    "**Enhanced Dijkstra Algorithm**, optimized for the shortest distance, "
    "fastest travel time, or cheapest cost."
)

st.divider()

cities = sorted(graph.get_cities())

col1, col2 = st.columns(2)

with col1:
    start = st.selectbox("Start City", cities, index=0)

with col2:
    end = st.selectbox("Destination City", cities, index=1 if len(cities) > 1 else 0)

preference = st.selectbox(
    "Route Preference",
    ["Shortest", "Fastest", "Cheapest"],
    help="Choose whether to optimize for distance, time, or cost."
)

find_route = st.button("🔍 Find Route", use_container_width=True)

st.divider()

if find_route:

    if start == end:
        st.warning("Start city and destination city are the same. Please select two different cities.")

    else:
        with st.spinner("Calculating optimal route..."):
            distances, previous = planner.dijkstra(start, end, preference)
            route = reconstruct_route(previous, start, end)

        if not route:
            st.error(
                f"No route could be found between **{start}** and **{end}**. "
                "These cities may not be connected in the dataset."
            )

        else:
            totals = compute_route_totals(graph, route)

            st.success("Route calculated successfully.")

            st.subheader("Recommended Route")
            st.markdown(f"### {' → '.join(route)}")
            st.caption(f"Preference: {preference}")

            metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)

            metric_col1.metric("Stops", len(route))

            if totals is not None:
                metric_col2.metric("Total Distance", f"{totals['distance']:.0f} km")
                metric_col3.metric("Total Time", f"{totals['time']:.1f} hrs")
                metric_col4.metric("Total Cost", f"₹{totals['cost']:.0f}")

            with st.expander("View route details"):
                st.write(
                    f"**From:** {start}  \n"
                    f"**To:** {end}  \n"
                    f"**Optimized for:** {preference}  \n"
                    f"**Number of intermediate stops:** {max(len(route) - 2, 0)}"
                )
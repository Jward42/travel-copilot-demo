"""City names for hotel searches near common airports; other codes search near the airport itself."""

CITIES = {
    "ATL": "Atlanta", "AUS": "Austin", "BNA": "Nashville", "BOS": "Boston", "BWI": "Baltimore",
    "CHS": "Charleston, SC", "CLT": "Charlotte", "DCA": "Washington, DC", "DEN": "Denver",
    "DFW": "Dallas", "DTW": "Detroit", "EWR": "Newark", "FLL": "Fort Lauderdale", "HNL": "Honolulu",
    "IAD": "Washington, DC", "IAH": "Houston", "JFK": "New York", "LAS": "Las Vegas", "LAX": "Los Angeles",
    "LGA": "New York", "MCO": "Orlando", "MIA": "Miami", "MSP": "Minneapolis", "MSY": "New Orleans",
    "OAK": "Oakland", "ORD": "Chicago", "PDX": "Portland, OR", "PHL": "Philadelphia", "PHX": "Phoenix",
    "PSP": "Palm Springs", "SAN": "San Diego", "SAT": "San Antonio", "SEA": "Seattle", "SFO": "San Francisco",
    "SJC": "San Jose", "SLC": "Salt Lake City", "SMF": "Sacramento", "SNA": "Orange County, CA",
    "STL": "St. Louis", "TPA": "Tampa", "YVR": "Vancouver", "LHR": "London", "CDG": "Paris",
    "NRT": "Tokyo", "HND": "Tokyo", "MEX": "Mexico City", "CUN": "Cancun",
}


def hotel_query(airport: str) -> str:
    city = CITIES.get(airport)
    return f"hotels in {city}" if city else f"hotels near {airport} airport"

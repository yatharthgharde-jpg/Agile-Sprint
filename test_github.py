from app import get_github_data
total, completed, in_progress, todo, high, med, low, blocked = get_github_data()
print(f"Total: {total}, Completed: {completed}, Todo: {todo}")
print(f"Bugs - High: {high}, Med: {med}, Low: {low}")

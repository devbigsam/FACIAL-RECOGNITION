import os

def main():
    while True:
        print("\nFacial Recognition System")
        print("1. Register Face")
        print("2. Train Model")
        print("3. Unlock")
        print("4. Exit")

        choice = input("Choose an option: ")

        if choice == '1':
            os.system('venv\Scripts\python.exe register.py')
        elif choice == '2':
            os.system('venv\Scripts\python.exe train.py')
        elif choice == '3':
            os.system('venv\Scripts\python.exe unlock.py')
        elif choice == '4':
            break
        else:
            print("Invalid choice.")

if __name__ == "__main__":
    main()

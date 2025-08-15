# human model control ppo : 5000 iterations 
# python3 main.py -d ../data/metadata_ram_muscle_nonexo.txt -a ppo -t wm -wp human-free-mode -sp ram-human-ppo-1
# python3 main.py -d ../data/metadata_ram_muscle_nonexo.txt -a ppo -t wm -wp human-free-mode -sp ram-human-ppo-2
# python3 main.py -d ../data/metadata_ram_muscle_nonexo.txt -a ppo -t wm -wp human-free-mode -sp ram-human-ppo-3
# python3 main.py -d ../data/metadata_ram_muscle_nonexo.txt -a ppo -t wm -wp human-free-mode -sp ram-human-ppo-4 
# python3 main.py -d ../data/metadata_ram_muscle_nonexo.txt -a ppo -t wm -wp human-free-mode -sp ram-human-ppo-5 


python3 main.py -d ../data/metadata_ram_muscle_nonexo.txt -a ppo -t wm -wp human-free-mode -sp ram-human-ppo-9


# human with exo 
python3 main.py -d ../data/metadata_ram_muscle_exo.txt -a ppo -t wm -wp human-zero-torque-mode -sp ram-human-ppo-1

python3 main.py -d ../data/metadata_ram_muscle_exo.txt -a ppo -t wm -wp human-zero-torque-mode -sp ram-human-ppo-4  
python3 main.py -d ../data/metadata_ram_muscle_exo.txt -a ppo -t wm -wp human-zero-torque-mode -sp ram-human-ppo-5

python3 main_test_config.py -d ../data/metadata_ram_muscle_exo.txt -a ppo -t wm -wp human-zero-torque-mode -sp ram-human-ppo-1

python3 main.py -d ../data/metadata_ram_muscle_exo.txt -a ppo -t wm -wp human-exo-assistive-torque-mode -sp ram-human-ppo-1  


python3 main.py -d ../data/metadata_ram_muscle_assistive_exo.txt -a ppo -t wm -wp human-exo-assistive-torque-mode -sp ram-human-ppo-1  
python3 main.py -d ../data/metadata_ram_muscle_assistive_exo.txt -a ppo -t wm -wp human-exo-assistive-torque-mode -sp ram-human-ppo-1


python3 main.py -d ../data/metadata_ram_muscle_zero_exo.txt -a ppo -t wm -wp human-exo-zero-torque-mode -sp ram-human-ppo-6  


./render/render ../data/metadata_ram_muscle_nonexo.txt ../trained_policy/human-free-mode/ram-human-ppo-9/current_human.pt ../trained_policy/human-free-mode/ram-human-ppo-9/current_muscle.pt
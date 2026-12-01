# Pika Metapopulation: Incidence Function Model

Interactive simulation of a 76-patch American pika metapopulation (Bodie network) using an Incidence Function Model.
It runs five virtual experiments: whole network, isolated sub-networks, and removal of the main patch, the middle
stepping-stones or the top four hubs. Sliders control regional stochasticity (σ), dispersal (α), area scaling (x) and
simulation length, and a checkbox toggles the rescue effect.

## Running

```bash
git clone https://github.com/Shagnik2004/pika-metapopulation-ifm.git
cd pika-metapopulation-ifm
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python pika_metapopulation_ifm.py
```

The script needs a GUI backend for Matplotlib (Tk or Qt). On Ubuntu, `sudo apt install python3-tk` is enough.

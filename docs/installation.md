# Installation: from an empty computer to the running demo

[Return to project](../README.md) · [User manual](user-manual.md) · [Manual of the code and the experiments](starter.md)

The demo has a server, five households in containers and a dashboard, all on one PC. One or two Raspberry Pis can join as
extra households. The installation downloads about 1.2 GB. With a fast connection, count on about 15 minutes for steps 2
to 4, and half an hour for the first Raspberry Pi.

Type the commands in a terminal, one line at a time. Text after `#` is an explanation.

## 1. What you need

- A PC with Ubuntu 24.04, 8 GB of memory (the demo uses at most 3.4 GB) and 8 GB of free disk space (it uses about 5 GB).
- Windows 11 should also work, with 16 GB of memory (WSL 2 gets half of it), but this is **not tested**. In PowerShell:
  `wsl --install -d Ubuntu-24.04`. Install Docker Desktop, and switch on Ubuntu-24.04 under Settings > Resources > WSL
  integration. Then type all commands below in the Ubuntu window, and leave out the two lines about Docker in step 2. Type
  `cd` first: the project must be in your Linux home folder, not under `/mnt/c`.

## 2. Install the programs

```bash
sudo apt-get update
sudo apt-get install -y git curl python3-venv
sudo apt-get install -y docker.io docker-compose-v2 docker-buildx
sudo usermod -aG docker $USER                # you may use Docker without sudo; log out and in again after this line
```

Check after you have logged in again: `docker compose version` must answer, and `docker ps` must not say "permission denied".

## 3. Get the project and make the household files

```bash
git clone https://github.com/MahmoudAsadi97/P-Federated-_Learning_Electricity-consumption.git netload
cd netload
git switch starter                           # only while this branch is not part of main yet
mkdir -p data/raw
curl -L -o data/raw/raw.zip https://github.com/MahmoudAsadi97/P-Federated-_Learning_Electricity-consumption/releases/download/dataset-v1.0/raw.zip
echo "854b18f4adfd269675baabe7388578f4a1b7bb440529c09854fa0952574ae449  data/raw/raw.zip" | sha256sum --check
python3 -m venv .venv
source .venv/bin/activate
pip install pandas==2.2.3 numpy==2.3.5 tzdata
python -m netload.ingest                     # reads all 2,400 meters: about 1 minute
python -m netload.households                 # draws the 216 households
python -m netload.export                     # writes one file per household in data/processed/households
git status --short data                      # prints nothing: your lists are equal to those of the study
```

## 4. Start the demo

```bash
docker compose up --build                    # the first time: some minutes, it downloads about 600 MB
docker compose up                            # every other time, also without internet: 10 seconds
```

After about 2 minutes comes the line `containers_s1: finished`: three rounds of training are done. Open
<http://localhost:8501>. The [user manual](user-manual.md) explains the dashboard. Stop with Ctrl-C, then
`docker compose down`.

## 5. Add a Raspberry Pi

You need a Raspberry Pi 4 or 5 with at least 2 GB of memory and 2 GB of free space. It needs no Docker and no copy of this
project, only the file of its own household: 1774 for the first board, 1937 for the second.

**The card.** Use Raspberry Pi Imager 2.0 or newer from raspberrypi.com: older versions do not apply the settings to the newest
system. Choose Raspberry Pi OS (64-bit), and fill in a name such as `pi1`, the user `pi` with a password, and your Wi-Fi.
Switch on SSH.

**The network.** PC and board must be in the same network. Many school and public networks do not let two devices talk to each
other: use your own router or the hotspot of a phone. A board without a screen only knows the Wi-Fi that you typed in Imager:
type the one of the demo day, or connect the board to the router with a cable.

**On Windows** (not tested) also do this:

- Open the port, in PowerShell as administrator. The second line closes it after the demo.
  ```powershell
  New-NetFirewallRule -DisplayName "Flower" -Direction Inbound -Protocol TCP -LocalPort 8000 -Action Allow -Profile Private
  Remove-NetFirewallRule -DisplayName "Flower"
  ```
- Set the network to private, under Settings > Network & internet. Windows makes every new network public, and there the rule
  does nothing.
- If Windows asks whether Docker Desktop Backend may use the network, choose Allow. After Cancel, delete the block rules of
  Docker Desktop Backend in Windows Defender Firewall: they win over the rule above.
- In the Ubuntu window, once: `sudo systemctl disable --now systemd-timesyncd`. Otherwise Windows and Ubuntu both set the
  clock. It can then jump, and Flower refuses a board when the clocks differ.

**The addresses.** In this example the PC is 192.168.1.20 and the board is 192.168.1.31.

- The board: look in the list of devices of your router or phone, or type `hostname -I` on the board itself, with a screen and
  a keyboard. `ping -4 pi1.local` on the PC (on Windows in PowerShell) often shows it too.
- The PC: type `hostname -I` and take the address that begins like the one of the board; the others, such as 172.17.0.1, belong
  to Docker. On Windows, type `ipconfig` in PowerShell and take the IPv4 address of your Wi-Fi or cable.

**On the PC**, in the project folder. The first time, answer `yes`; then type the password of the board:

```bash
ssh pi@192.168.1.31 mkdir -p netload
scp scripts/pi_client.sh data/processed/households/1774.npz pi@192.168.1.31:netload/
```

**On the board** (`ssh pi@192.168.1.31`), only the first time:

```bash
cd netload
python3 -m venv venv
source venv/bin/activate
pip install flwr==1.47.0 torch==2.9.1        # some minutes; torch 2.10.0 does not start on a Raspberry Pi 4
```

**On the board**, every time. The demo must be running on the PC (`docker compose up`, as in step 4). Leave this window open:

```bash
curl http://192.168.1.20:8000                # the board reaches the PC if the answer is {"detail":"Not Found"}
bash ~/netload/pi_client.sh 192.168.1.20 1774
```

The board is connected when it shows a line `SuperNode ID:` with a number. Do the same with household 1937 on the second
board.

**The clock of the board must be right**: Flower refuses a board that is more than 5 seconds ahead of the PC or more than 5
minutes behind. With internet the board sets its clock by itself. Without internet it can be wrong after every start. This line,
typed **on the PC**, gives the board the time of the PC. The script then connects by itself:

```bash
ssh -t pi@192.168.1.31 sudo date -s @$(date +%s)        # the time as the number of seconds since 1970
```

**On the PC**: when the demo has said `containers_s1: finished`, start the run of 5 rounds in a second terminal in the project
folder. It takes 5 to 6 minutes and prints nothing until the end: watch the first view of the dashboard.

```bash
docker compose run --rm run experiments/demo_pi.yaml
```

With one board, first write `clients: 6` in `experiments/demo_pi.yaml`. How to check success criteria 7 and 8 after the run is
in the [manual of the code](starter.md#demo-5-containers-api-dashboard-and-raspberry-pis).

**Use the demo only in your own network, and stop it after use.** Port 8000 of the PC has no password: whoever reaches it can
start code on all clients, or join as a client. The models travel without encryption. Flower warns about this at the start. It
can also work with certificates and a list of known clients, but that is outside the scope of this project.

## 6. If something goes wrong

| Message | Cause | What to do |
|---|---|---|
| `permission denied while trying to connect to the docker API` | you are not in the group `docker` yet | log out and in again; on Windows `wsl --shutdown` in PowerShell, then start Docker Desktop again |
| `The command 'docker' could not be found in this WSL 2 distro` | on Windows: Docker Desktop is not running | start it from the Start menu and wait until it is ready |
| `bind source path does not exist: …/households/982.npz` | the household files are not there | step 3 again, from `python -m netload.ingest` |
| `failed to bind host port 0.0.0.0:8000/tcp: address already in use` (or 8080, 8501) | another program uses this port | `sudo ss -ltnp` shows which one: stop it |
| `only 6 of 7 clients are connected` in `log.txt` of the run | a client was not there; the server waits 1 minute | start this client, then the run again |
| on the board: `Connection attempt failed, retrying …` | the board does not reach the PC | is the demo running? If yes: wrong address, firewall, or a network that keeps devices apart |
| on the board, again and again: `SuperNode terminated gracefully.` | the clock of the board is wrong: the script shows both clocks | step 5, "The clock of the board" |
| on the board: `address already in use`, with port 9094 | a client already runs on this board | stop the other one with Ctrl-C twice, or restart the board |
| on the board: `Illegal instruction` | torch 2.10.0 on a Raspberry Pi 4 | `pip install torch==2.9.1` |

When something stops during a run: see the [user manual](user-manual.md#when-something-stops).

## 7. Remove everything

On the PC, in the project folder:

```bash
docker compose down
docker image rm netload-flower netload-web
docker builder prune                         # asks first; it removes the saved build steps of all your projects
cd ..
sudo rm -r netload                           # the whole project folder; sudo, because the containers made some of its files
```

On the board: `rm -r ~/netload ~/.flwr ~/.cache/pip`.

## 8. Tested and not tested

Tested on 1 January 2027 with the commands of this page (`evidence/rehearsal_demo.txt`):

- Steps 2 to 5 and 7 on a fresh Ubuntu 24.04 with two emulated Raspberry Pi 4, one with Debian 12 and one with Debian 13.
  Steps 2 and 3 took 2 minutes, and the packages of a board 3 minutes. In step 4 the two images were already there: they had
  been built before, on another system.
- The `ssh` and `scp` lines between two Ubuntu systems, and Flower's answer to a client with a wrong clock.
- Every row of the table in step 6, except `Illegal instruction` and the one about WSL 2.

Not tested: a real Raspberry Pi, Windows, WSL 2, Docker Desktop, the line that sets the clock, and the first build of the
images on a fresh computer. PyTorch's own site was blocked on the test computer, so the image had the same version of PyTorch
from another source.

FROM nvidia/cuda:12.9.1-devel-ubuntu24.04

# Install essential packages
RUN apt-get update \
&& DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    gnupg \
    lsb-release \
    sudo \
    git \
    build-essential \
    cmake \
    python3 \
    python3-pip \
    python3-venv \
    doxygen \
    libopenblas-dev \
    xclip \
    gdb \
    plantuml \
    && rm -rf /var/lib/apt/lists/*

# Remove any existing user using this UID
RUN OLD_USER=$(getent passwd 1000 | cut -d: -f1) && \
    if [ -n "$OLD_USER" ]; then userdel -r "$OLD_USER"; fi

# Create a non-root user 'code' (UID 1000) 
ARG USERNAME=code
ARG USER_UID=1000
ARG USER_GID=$USER_UID

RUN if ! getent group ${USER_GID} >/dev/null; then \
        groupadd --gid ${USER_GID} ${USERNAME}; \
    fi; \
    if ! id -u ${USER_UID} >/dev/null 2>&1; then \
        useradd --uid ${USER_UID} --gid ${USER_GID} -m ${USERNAME}; \
    fi; \
    echo "${USERNAME} ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/${USERNAME} \
        && chmod 0440 /etc/sudoers.d/${USERNAME}

#### Devcontainer NeoVim setup #####
RUN apt-get update && apt-get install -y zsh
RUN chsh -s /usr/bin/zsh code
ENV SHELL=/usr/bin/zsh

USER $USERNAME
RUN sh -c "$(curl -fsSL https://raw.githubusercontent.com/ohmyzsh/ohmyzsh/master/tools/install.sh)" "" --unattended
USER root

# Install clang + clangd for LSP
RUN apt-get update && apt-get install -y clang clangd && rm -rf /var/lib/apt/lists/*

# RUN apt-get update && apt-get install -y neovim python3-venv unzip
RUN apt-get update && apt-get install -y \
    software-properties-common curl git python3-venv unzip trash-cli \
    && add-apt-repository ppa:neovim-ppa/unstable -y \
    && apt-get update && apt-get install -y neovim \
    && apt-get clean

RUN echo "alias rm='trash'" >> /home/$USERNAME/.zshrc

RUN git clone --depth 1 https://github.com/wbthomason/packer.nvim \ 
         ~/.local/share/nvim/site/pack/packer/start/packer.nvim

RUN git config --global --add safe.directory /workspace
#####

USER $USERNAME
WORKDIR /workspace

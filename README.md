# Reconhecimento facial com webcam

Projeto em Python que abre a câmara com **OpenCV**, deteta faces em tempo real com **face_recognition**, compara com fotos na pasta `dataset/` e mostra o **nome** (nome do ficheiro, sem extensão) por cima de cada rosto.

## Requisitos

- Python 3.9 ou superior (recomendado 3.10+)
- Webcam
- Windows: instalar [Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) (carga de trabalho “Desktop development with C++”) pode ser necessário para compilar **dlib**, dependência do `face_recognition`. Em alternativa, procure rodas pré-compiladas de `dlib` compatíveis com a sua versão de Python.

## Estrutura

```
face-recognition-project/
├── dataset/              # Uma face por imagem; nome do ficheiro = nome da pessoa
├── unknown_faces/        # Criada automaticamente — recortes guardados com tecla U (ou auto, se ativar)
├── face_recognition_system.py
├── requirements.txt
└── README.md
```

## Instalação

1. Abra um terminal na pasta do projeto:

   ```bash
   cd face-recognition-project
   ```

2. (Opcional) Crie um ambiente virtual:

   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```

3. Instale as dependências:

   ```bash
   pip install -r requirements.txt
   ```

   Se a instalação de `dlib` falhar no Windows, atualize o `pip` e tente de novo; em último caso, instale um pacote `dlib` com wheel para a sua versão de Python a partir de uma fonte fidedigna.

## Como executar

```bash
python face_recognition_system.py
```

- Coloque fotos em `dataset/` (por exemplo `joao.jpg`, `maria.png`). Deve haver **uma face principal** por imagem; o nome mostrado no vídeo é o **nome do ficheiro sem extensão**.
- Prima **Q** para sair.

## Controles

| Tecla | Ação |
|--------|------|
| **Q** | Sair |
| **R** | Recarregar faces a partir da pasta `dataset/` |
| **A** | Adicionar face: na consola, escreva o nome (será o nome do ficheiro `.jpg`) e prima Enter; é capturado um frame e guardado o recorte da maior face (ou a imagem completa se não houver face) |
| **U** | Guardar na pasta `unknown_faces/` o recorte da **primeira** face detetada no frame atual |

## Comportamento

- **Retângulos** à volta das faces; **verde** = reconhecido, **vermelho** = desconhecido.
- **FPS** no canto superior esquerdo.
- Se **nenhuma face** for detetada num frame, aparece a mensagem `Nenhuma face detetada`.
- Imagens do `dataset` sem face detetável são **ignoradas** com aviso na consola.

## Bonus no código

- **Novas faces**: tecla **A** (ver acima).
- **Guardar desconhecidos**: tecla **U**; opcionalmente, em `face_recognition_system.py`, defina `AUTO_SAVE_UNKNOWN_FACES = True` para gravação automática com intervalo mínimo (`UNKNOWN_SAVE_COOLDOWN_SEC`).

## Notas

- A deteção usa o modelo **HOG** (rápido em CPU). Para maior precisão em troca de desempenho, pode alterar `model="hog"` para `model="cnn"` em `face_locations` (requer normalmente GPU com `dlib` compilado com CUDA).
- Ajuste `MATCH_TOLERANCE` (por defeito `0.6`) se tiver muitos falsos positivos ou falsos negativos.

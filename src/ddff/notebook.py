import marimo

__generated_with = "0.18.4"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    import os
    import re

    import mlflow
    import h5py
    import numpy as np
    return h5py, mlflow, mo, np, os, re


@app.cell
def _(h5py, np):
    from torch.utils.data import Dataset, DataLoader


    class VGGTrainVal(Dataset):
        def __init__(self, path, train=True, inmemory=False):
            self.file = h5py.File(path, "r")
            self.inmemory = inmemory

            suffix = "train" if train else "val"

            self.inputs = self.file[f"stack_{suffix}"]
            self.outputs = self.file[f"disp_{suffix}"]

            if inmemory:
                self.inputs = self.inputs[:]
                self.outputs = self.outputs[:]

        def __len__(self):
            return self.outputs.shape[0]

        def __getitem__(self, index):
            return (
                self.inputs[index].astype(np.float32) / 255,
                self.outputs[index].astype(np.float32),
            )
    return (VGGTrainVal,)


@app.cell
def _(h5py, mo):
    with h5py.File("../../data/ddff-dataset-trainval.h5", "r") as _f:
        _image1 = _f["stack_train"][200, 0]
        _image2 = _f["disp_train"][200]

    mo.image_compare(_image1, _image2)
    return


@app.cell
def _():
    import torch
    from torch import nn
    import copy
    return nn, torch


@app.cell
def _(nn, re, torch):
    class VGG16(nn.Module):
        def __init__(self):
            super().__init__()

            class Module(nn.Sequential):
                def __init__(self, in_params, out_params, *args, **kwargs):
                    super().__init__(
                        nn.Conv2d(in_params, out_params, 3, padding=1),
                        nn.BatchNorm2d(out_params),
                        nn.ReLU(),
                        *args,
                        **kwargs,
                    )

            class EncoderModule(nn.Sequential):
                def __init__(
                    self,
                    in_params,
                    out_params,
                    n_conv,
                    *args,
                    dropout=False,
                    skip_connect=False,
                    **kwargs,
                ):
                    self.skip_connect = skip_connect

                    super().__init__(
                        Module(in_params, out_params),
                        *([Module(out_params, out_params)] * (n_conv - 1)),
                        nn.MaxPool2d(2, stride=2),
                        *([nn.Dropout2d()] if dropout else []),
                        *args,
                        **kwargs,
                    )

                def forward(self, input):
                    for module in self:
                        if self.skip_connect and isinstance(module, nn.MaxPool2d):
                            self.saved_output = input
                        input = module(input)
                    return input

            class DecoderModule(nn.Sequential):
                def __init__(
                    self,
                    in_params,
                    out_params,
                    n_conv,
                    *args,
                    dropout=False,
                    skip_connect=False,
                    **kwargs,
                ):
                    self.skip_connect = skip_connect

                    super().__init__(
                        nn.ConvTranspose2d(
                            in_params,
                            in_params,
                            4,
                            padding=1,
                            stride=2,
                            bias=False,
                        ),
                        Module(in_params * 2, in_params)
                        if self.skip_connect
                        else Module(in_params, in_params),
                        *([Module(in_params, in_params)] * (n_conv - 2)),
                        Module(in_params, out_params),
                        *([nn.Dropout2d()] if dropout else []),
                        *args,
                        **kwargs,
                    )

                def forward(self, input, skip_input=None):
                    for module in self:
                        input = module(input)
                        if self.skip_connect and isinstance(
                            module, nn.ConvTranspose2d
                        ):
                            input = torch.cat((skip_input, input), 1)
                    return input

            self.encoder = nn.ModuleList(
                [
                    EncoderModule(3, 64, 2),
                    EncoderModule(64, 128, 2),
                    EncoderModule(128, 256, 3, dropout=True, skip_connect=True),
                    EncoderModule(256, 512, 3, dropout=True),
                    EncoderModule(512, 512, 3, dropout=True),
                ]
            )

            self.decoder = nn.ModuleList(
                [
                    DecoderModule(512, 512, 3, dropout=True),
                    DecoderModule(512, 256, 3, dropout=True),
                    DecoderModule(256, 128, 3, dropout=True, skip_connect=True),
                    DecoderModule(128, 64, 2),
                    DecoderModule(64, 1, 2),
                ]
            )

            self.scoring = nn.Conv2d(10, 1, 1, bias=False)

            self._init_encoder()
            self._init_encoder()

        def forward(self, x: torch.Tensor):
            x = torch.movedim(x, -1, -3)
            x = torch.reshape(x, (-1, 3, 224, 224))

            skip_connections = list()

            for i, module in enumerate(self.encoder):
                x = module(x)
                if module.skip_connect:
                    skip_connections.append(module.saved_output)

            for i, module in enumerate(self.decoder):
                x = module(
                    x,
                    skip_connections.pop() if module.skip_connect else None,
                )

            x = torch.reshape(x, (-1, 10, 224, 224))

            x = self.scoring(x)

            x = torch.squeeze(x, dim=1)

            return x

        def _init_encoder(self):
            from torchvision.models import vgg16_bn, VGG16_BN_Weights

            def count_trainable_layers(m):
                def is_trainable_layer(l):
                    for _, param in l.named_parameters():
                        if param.requires_grad:
                            return True

                    return False

                if isinstance(m, nn.Sequential):
                    return sum([1 if is_trainable_layer(l) else 0 for l in m])

                return 0

            vgg16_bn_model = vgg16_bn(weights=VGG16_BN_Weights.IMAGENET1K_V1)
            c = 0
            for encoder_module in self.encoder:
                for module in encoder_module:
                    new_state_dict = module.state_dict()
                    for key in module.state_dict().keys():
                        name = key[key.rfind(".") + 1 :]
                        key_idx = int(re.search(r"\d+", key).group(0))
                        flat_idx = c + key_idx
                        flat_key = f"{flat_idx}.{name}"
                        if name in {"weight", "bias"}:
                            new_state_dict[key] = (
                                vgg16_bn_model.features.state_dict()[flat_key]
                            )

                    module.load_state_dict(new_state_dict)

                    c += (
                        len(module)
                        if isinstance(module, nn.Sequential)
                        else 0
                        if isinstance(module, nn.Dropout2d)
                        else 1
                    )

        def _init_decoder(self):
            def init_weights(m):
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                    if hasattr(m, "bias") and m.bias is not None:
                        nn.init.normal_(m.bias)
                if isinstance(m, nn.ConvTranspose2d):
                    nn.init.constant_(m.weight, 0.5)

            for module in self.decoder:
                module.apply(init_weights)

            init_weights(self.scoring)
    return (VGG16,)


@app.cell
def _(VGG16, VGGTrainVal, mlflow, nn, os, torch):
    class Trainer:
        def __init__(
            self,
            batch_size: int = 10,
            epochs: int = 200,
            lr: float = 1e-3,
            lr_decay: float = 0.975,
            momentum: float = 0.9,
            weight_decay: float = 5e-4,
            checkpoint_uri: str | None = None,
        ):
            self.params = locals()
            for item in self.params.items():
                setattr(self, *item)

            filepath = os.path.join(
                os.path.dirname(__file__), "../../data/ddff-dataset-trainval.h5"
            )
            from torch.utils.data import DataLoader

            self.train_loader = DataLoader(
                dataset=VGGTrainVal(filepath, train=True),
                batch_size=self.batch_size,
            )
            self.val_loader = DataLoader(
                dataset=VGGTrainVal(filepath, train=False),
                batch_size=self.batch_size,
            )

            self.device = torch.device("cuda:0")

            if checkpoint_uri is not None:
                self.model = mlflow.pytorch.load_model(checkpoint_uri)
            else:
                self.model = VGG16()

            self.model = self.model.to(self.device)

            if torch.cuda.device_count() > 1:
                self.model = nn.DataParallel(self.model)
            else:
                self.model.compile()

            self.optim = torch.optim.SGD(
                self.model.parameters(),
                lr=lr,
                momentum=momentum,
                weight_decay=weight_decay,
            )

            def _loss(y, Y):
                mask = (Y > 0).float()
                mse = torch.nn.functional.mse_loss(y, Y, reduction="none") * mask
                loss = torch.mean(mse.sum(dim=(-1, -2)) / mask.sum(dim=(-1, -2)))
                return loss

            self.loss = _loss

        def __call__(self):
            with mlflow.start_run():
                mlflow.log_params(self.params)
                scheduler = torch.optim.lr_scheduler.ExponentialLR(
                    self.optim, gamma=self.lr_decay
                )
                for epoch in range(self.epochs):
                    self.model.train()

                    total_train_loss = 0
                    for i, batch in enumerate(self.train_loader):
                        last_train_loss = self.train_step(batch)
                        total_train_loss += last_train_loss

                        print(
                            f"\x1b[2KTraining: Batch {i + 1} of {len(self.train_loader)}, Loss: {last_train_loss:.3e}",
                            end="\r",
                        )
                    mean_train_loss = total_train_loss / len(self.train_loader)

                    self.model.eval()

                    total_val_loss = 0
                    for i, batch in enumerate(self.val_loader):
                        last_val_loss = self.val_step(batch)
                        total_val_loss += last_val_loss

                        print(
                            f"\x1b[2KValidating: Batch {i + 1} of {len(self.val_loader)}, Loss: {last_val_loss:.3e}",
                            end="\r",
                        )
                    mean_val_loss = total_val_loss / len(self.val_loader)

                    print(
                        f"Epoch {epoch} complete -- Training loss: {mean_train_loss:.3e}, Validation loss: {mean_val_loss:.3e}"
                    )

                    mlflow.log_metrics(
                        {"train_loss": mean_train_loss, "val_loss": mean_val_loss},
                        step=epoch,
                    )

                    if epoch % 5 == 0 or epoch == self.epochs - 1:
                        model_info = mlflow.pytorch.log_model(
                            pytorch_model=self.model,
                            name=f"ddff-vgg16-checkpoint-{epoch}",
                            step=epoch,
                        )

                    scheduler.step()

        def train_step(self, batch):
            x, Y = batch
            Y = Y.to(self.device)
            self.optim.zero_grad()
            y = self.model(x.to(self.device))
            loss = self.loss(y, Y)
            loss.backward()
            self.optim.step()
            return loss.item()

        def val_step(self, batch):
            x, Y = batch
            Y = Y.to(self.device)
            with torch.no_grad():
                y = self.model(x.to(self.device))
                loss = self.loss(y, Y)
            return loss.item()
    return (Trainer,)


@app.cell
def _(Trainer):
    trainer = Trainer()
    trainer()
    return


@app.cell
def _(torch):
    def predict(self, images: torch.Tensor):
        was_training = self.training

        self.eval()
        with torch.no_grad():
            pred = self.forward(images.reshape(-1, *images.shape[-4:]))

        self.train(was_training)

        return torch.clamp(
            pred.reshape(*images.shape[:-4], *images.shape[-3:-1]), 0, 1
        )
    return (predict,)


@app.cell
def _(h5py, mlflow, np, predict, torch):
    from PIL import Image

    _model_uri = "runs:/02ba8d0f2a5b4a5e9e883c1b91125da9/ddff-vgg16-checkpoint-20"
    loaded_model = mlflow.pytorch.load_model(_model_uri)

    IDX = 1000
    with h5py.File("../../data/ddff-dataset-trainval.h5", "r") as _f:
        _stack = torch.from_numpy(
            _f["stack_val"][IDX].astype(np.float32) / 255
        ).to("cuda:0")
        _disp = _f["disp_val"][IDX].astype(np.float32)
        _pred = predict(loaded_model, _stack).cpu().numpy()
        _orig = _f["stack_val"][IDX][5]
        Image.fromarray((_disp * 255).astype(np.uint8)).save(
            f"/tmp/disp_{IDX}.jpg"
        )
        Image.fromarray((_pred * 255).astype(np.uint8)).save(
            f"/tmp/pred_{IDX}.jpg"
        )
        Image.fromarray(_orig).save(f"/tmp/orig_{IDX}.jpg")
    return (loaded_model,)


@app.cell
def _(loaded_model):
    print(list(loaded_model.module.encoder[40].parameters()))
    return


if __name__ == "__main__":
    app.run()

/* Fields that take an image: choose a file, drop it, or paste it. */

const fields = [];

export const readFile = file => new Promise((done, fail) => {
    const reader = new FileReader();
    reader.onload = () => done(reader.result);
    reader.onerror = () => fail(new Error(`${file.name} cannot be read`));
    reader.readAsDataURL(file);
});

export const imageFile = transfer => [...transfer?.files ?? []].find(x => x.type.startsWith("image/"));

/** The file as base64, with everything that is stored in it. */
export async function readImage(file) {
    return (await readFile(file)).split(",")[1];
}

/** box: an empty .image-field. onChange(data URL or null) runs after every change. */
export function setupImageField(box, onChange) {
    const pick = document.createElement("button"), image = document.createElement("img"), text = document.createElement("span");
    const input = document.createElement("input"), clear = document.createElement("button");
    let value = null;
    pick.type = clear.type = "button";
    pick.className = "image-pick";
    pick.setAttribute("aria-label", `${box.dataset.label}: choose a file`);
    text.textContent = "Drop, paste or click to choose an image";
    Object.assign(image, {alt: "", hidden: true});
    Object.assign(input, {type: "file", accept: "image/png,image/jpeg,image/webp", hidden: true});
    Object.assign(clear, {className: "tool image-clear", textContent: "✕", hidden: true, title: "Remove the image"});
    clear.setAttribute("aria-label", clear.title);
    pick.append(image, text);
    box.append(pick, clear, input);

    async function set(data) {
        value = data;
        if (data) {
            image.src = data;
            await image.decode().catch(() => {
                value = null;
                throw new Error("This file is not an image the browser can read");
            }).finally(show);
        }
        show();
        await onChange(value);
    }
    function show() {
        image.hidden = clear.hidden = !value;
        text.hidden = Boolean(value);
    }
    const take = async file => file && set(await readFile(file));

    pick.addEventListener("click", () => input.click());
    input.addEventListener("change", async () => {
        const [file] = input.files;
        input.value = ""; // the same file can be chosen again
        await take(file);
    });
    clear.addEventListener("click", () => set(null));
    box.addEventListener("dragover", event => {
        event.preventDefault();
        box.classList.add("over");
    });
    box.addEventListener("dragleave", () => box.classList.remove("over"));
    box.addEventListener("drop", async event => {
        event.preventDefault();
        box.classList.remove("over");
        await take(imageFile(event.dataTransfer));
    });
    const field = {box, take, set, image, get value() { return value; }};
    fields.push(field);
    return field;
}

/** An image from the clipboard goes to the first visible field, an empty one if there is one. */
document.addEventListener("paste", event => {
    const file = imageFile(event.clipboardData);
    const visible = fields.filter(x => x.box.offsetParent);
    if (!file || !visible.length) return;
    event.preventDefault();
    (visible.find(x => !x.value) ?? visible.at(-1)).take(file);
});

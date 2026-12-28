/* A list like <select>, where every entry has a coloured badge. A <select> can only show text. */

export function makeBadge(kind) {
    const badge = document.createElement("span");
    badge.className = "badge";
    badge.dataset.kind = kind;
    badge.textContent = kind;
    return badge;
}

/** Turns <div class="picker"> with a button and a <ul> into a list. items: [{value, text, kind, note}]. An item with a note cannot be chosen. */
export function setupPicker(root, onChange) {
    const button = root.querySelector("button"), list = root.querySelector("ul");
    let items = [], value = "", active = -1, typed = "", typedAt = 0;

    const fill = (element, item) => {
        const text = document.createElement("span");
        text.className = "picker-text";
        text.textContent = item.text;
        element.replaceChildren(text, ...(item.kind ? [makeBadge(item.kind)] : []));
    };
    const usable = i => items[i] && !items[i].note;
    const next = (from, step) => {
        for (let i = from; i >= 0 && i < items.length; i += step) if (usable(i)) return i;
        return active;
    };
    function setActive(i) {
        active = i;
        [...list.children].forEach((x, n) => x.classList.toggle("active", n == i));
        button.setAttribute("aria-activedescendant", list.children[i]?.id ?? "");
        list.children[i]?.scrollIntoView({block: "nearest"});
    }
    function open(shown) {
        if (shown && button.disabled) return;
        list.hidden = !shown;
        button.setAttribute("aria-expanded", shown);
        if (shown) setActive(items.findIndex(x => x.value == value));
        else button.removeAttribute("aria-activedescendant");
    }
    function choose(i) {
        if (!usable(i)) return;
        open(false);
        if (items[i].value == value) return;
        picker.value = items[i].value;
        onChange();
    }
    const picker = {
        get value() { return value; },
        set value(wanted) {
            value = wanted;
            fill(button, items.find(x => x.value == wanted) ?? {text: items.length ? "Choose a checkpoint" : "No checkpoint found"});
            [...list.children].forEach((x, i) => x.setAttribute("aria-selected", items[i].value == wanted));
        },
        set disabled(on) {
            button.disabled = on;
            if (on) open(false);
        },
        set items(found) {
            items = found;
            list.replaceChildren(...items.map((item, i) => {
                const entry = document.createElement("li");
                entry.id = `${button.id}_${i}`;
                entry.setAttribute("role", "option");
                fill(entry, item);
                if (item.note) {
                    entry.setAttribute("aria-disabled", "true");
                    entry.title = item.note;
                }
                entry.addEventListener("click", () => choose(i));
                entry.addEventListener("mousemove", () => usable(i) && active != i && setActive(i));
                return entry;
            }));
        },
    };

    button.addEventListener("click", () => open(list.hidden));
    list.addEventListener("mousedown", event => event.preventDefault()); // the button keeps the focus
    button.addEventListener("blur", () => open(false));
    button.addEventListener("keydown", event => {
        const moves = {ArrowDown: () => next(active + 1, 1), ArrowUp: () => next(active - 1, -1), Home: () => next(0, 1), End: () => next(items.length - 1, -1)};
        if (moves[event.key]) {
            if (list.hidden) open(true);
            else setActive(moves[event.key]());
        } else if (event.key == "Escape" && !list.hidden) open(false);
        else if ((event.key == "Enter" || event.key == " ") && !list.hidden) choose(active);
        else if (event.key.length == 1 && event.key != " " && !event.ctrlKey && !event.metaKey && !event.altKey) {
            typed = (event.timeStamp - typedAt < 800 ? typed : "") + event.key.toLowerCase();
            typedAt = event.timeStamp;
            if (list.hidden) open(true);
            const found = items.findIndex((x, i) => usable(i) && x.text.toLowerCase().startsWith(typed));
            if (found >= 0) setActive(found);
        } else return;
        event.preventDefault();
        event.stopPropagation(); // Escape also interrupts
    });
    return picker;
}

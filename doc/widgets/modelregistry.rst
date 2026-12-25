.. _model registry:

Model Registry
==============

.. container:: lang-en

   **What models do I have, and which one should I use?** The models you have downloaded and your
   own versions, with where each one comes from, how it did, and how much disk it takes.

   **Input**: **Foundation Model** (optional), to go straight to that one.

   **Outputs**: **Foundation Model**, the chosen one; and **Versions**, a table with all of them, to
   sort or filter them with other widgets.

   **The tree.** Each version hangs from the one it comes from. *Last evaluation* always shows
   the figure next to that of the best reference: in green if it improves on it, and in orange if it
   does not or if the difference may be chance.

   **States.** A version of your own begins as a *draft*. It can be *validated* only after
   evaluating it on this computer with :ref:`foundation evaluation`, and then it can be made the
   *active* one. **Go back to the previous one** returns to the version that was active before.
   An *archived* one still works in the workflows that use it, but the lists of the other
   widgets do not offer it. If something cannot be done, the widget says why.

   **Compare** shows what changes between two versions: how they were made, their data, their
   base, their licence and their libraries. Their figures are put side by side only if they were
   measured with the same data and the same cuts; otherwise it says so, and each one is shown
   with its own reference.

   **Files.** **Export** saves a version in a file, to keep it or take it to another computer. If
   its licence forbids distributing it, you are told: the file is for your own use. **Import** asks
   you to accept the licence. The evaluations that come in the file are shown as *imported*: they
   were not measured here, and they are not enough to validate the version.

   **Deleting** says first what is lost, how much it frees and which versions come from it, and offers
   to archive or export instead. It cannot be undone. A model that others need, or that is being
   used, cannot be deleted.

   **Space on disk.** What each model takes, that is, what you would get back by deleting it. Files
   shared by several versions are saved only once. **Clean up** removes only what you tick:
   weights that no version uses, interrupted downloads and, if you ask for it, paused trainings,
   which could then not be resumed. It never touches your models nor a training that is running.

   **Trainings.** The ones that are running or paused appear in the list with the space they take, and
   each version made here keeps its curve, its recipe and the data it learnt from.

.. container:: lang-es

   **¿Qué modelos tengo, y cuál uso?** Los modelos que has descargado y tus propias versiones, con
   de dónde sale cada una, qué tal le fue y cuánto ocupa en el disco.

   **Entrada**: **Foundation Model** (opcional), para ir directamente a ese.

   **Salidas**: **Foundation Model**, el elegido; y **Versions**, una tabla con todas, para
   ordenarlas o filtrarlas con otros widgets.

   **El árbol.** Cada versión cuelga de aquella de la que sale. *Última evaluación* enseña siempre
   la cifra junto a la de la mejor referencia: en verde si la mejora, y en naranja si no o si la
   diferencia puede ser azar.

   **Estados.** Una versión propia empieza como *borrador*. Solo se puede *validar* después de
   evaluarla en este ordenador con :ref:`foundation evaluation`, y entonces se puede poner como
   *activa*. **Volver a la anterior** recupera la versión que estaba activa antes. Una
   *archivada* sigue funcionando en los flujos que la usan, pero las listas de los demás widgets
   no la ofrecen. Si algo no se puede hacer, el widget dice por qué.

   **Comparar** enseña qué cambia entre dos versiones: cómo se hicieron, sus datos, su base, su
   licencia y sus bibliotecas. Sus cifras solo se ponen una al lado de otra si se midieron con los
   mismos datos y los mismos cortes; si no, se dice, y cada una se enseña con su propia
   referencia.

   **Ficheros.** **Exportar** guarda una versión en un fichero, para conservarla o llevarla a otro
   ordenador. Si su licencia prohíbe distribuirla, se avisa: el fichero es para tu propio uso.
   **Importar** pide aceptar la licencia. Las evaluaciones que vienen en el fichero se enseñan como
   *importadas*: no se midieron aquí, y no bastan para validar la versión.

   **Borrar** dice antes qué se pierde, cuánto libera y qué versiones salen de ella, y ofrece
   archivar o exportar en su lugar. No se puede deshacer. Un modelo que otros necesitan, o que se
   está usando, no se puede borrar.

   **Espacio en el disco.** Lo que ocupa cada modelo, es decir, lo que recuperarías al borrarlo. Los
   ficheros que comparten varias versiones se guardan una sola vez. **Limpiar** quita solo lo que
   marques: pesos que no usa ninguna versión, descargas a medias y, si lo pides, entrenamientos en
   pausa, que ya no se podrían seguir. Nunca toca tus modelos ni un entrenamiento en marcha.

   **Entrenamientos.** Los que están en marcha o en pausa salen en la lista con lo que ocupan, y cada
   versión hecha aquí conserva su curva, su receta y los datos de los que aprendió.

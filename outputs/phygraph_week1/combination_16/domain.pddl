(define (domain domain_name)
    (:requirements :strips :typing :equality :negative-preconditions
                   :disjunctive-preconditions :existential-preconditions
                   :conditional-effects)
    (:predicates
		(table ?t) ; ?t is a table.
		(rack ?r) ; ?r is a rack (including any kind of rack, such as a drying rack).
		(pot ?p) ; Object ?p is a pot.
		(drawer ?d) ; ?d is a drawer
		(bowl ?b) ; ?b is a bowl.
		(cup ?c) ; c is a cup or a mug
		(lid ?l) ; object ?l is a lid
		(scoop ?s) ; object s is a scoop
		(holder ?h) ; h is a holder
		(plate ?p) ; object p is a plate
		(remote ?o) ; object ?o is a remote
		(tap ?t) ; object ?t is a tap
		(rod ?o) ; object o is a rod
		(sink ?s) ; s is a sink.
		(box ?b) ; object b is a box
		(bin ?b) ; b is a bin
		(bed ?b) ; b is a bed
		(bedspread ?b) ; object ?b is a bedspread
		(chair ?c) ; c is a chair
		(couch ?c) ; object c is a couch
		(counter ?c) ; ?c is a counter
		(board ?b) ; b is a board
		(pack ?p) ; object p is a pack
		(whiteboard_stand ?s) ; s is a whiteboard stand
		(stove ?s) ; ?s is a stove
		(storage_box ?b) ; b is a storage box
		(trash_chute ?t) ; ?t is a trash chute
		(wall ?w) ; ?w is a wall
		(clear ?o) ; object ?o is clear (nothing on it)
		(holding ?r ?o) ; Robot r is holding object o (where o can be either an item or a tool).
		(hand_free ?r) ; True if robot r's hand is free, i.e., not holding any object.
		(is_open ?x) ; Object ?x, which may be a pot, drawer, or any other openable object, is open.
		(folded ?o) ; object ?o is folded
		(unfolded ?o) ; Object ?o is unfolded, i.e., in an extended or spread out state as in the original two .
		(stirred ?b) ; bowl b has been stirred
		(wiped ?o) ; Object ?o is wiped, which can be either a bowl or a table.
		(slid ?o) ; object o has been slid
		(scrunched ?o) ; object o is scrunched or deformed
		(pushed ?o) ; object o has been pushed
		(pressed ?o) ; object ?o is pressed
		(box_contains ?b) ; box b contains content
		(contains ?b) ; bowl b contains content
		(emptied ?o) ; object ?o has been emptied
		(is_coiled ?o) ; object ?o is in a coiled or tangled state
		(is_pulled ?o) ; Object o is in the pulled state or has been pulled.
		(is_straightened ?b) ; bedspread ?b is straightened
		(leaning_on_wall ?o ?w) ; object ?o is leaning on wall ?w
		(poured ?from ?to) ; contents from ?from have been poured into ?to
		(spacebar_pressed ?l) ; spacebar on laptop l has been pressed
		(scoop_contains ?s) ; scoop s contains content
		(fixed ?t) ; object ?t is fixed
		(broken ?t) ; object ?t is broken
		(on ?o1 ?o2) ; object ?o1 is on object ?o2
		(on_table ?o ?t) ; Object ?o is on table ?t.
		(on_rack ?o ?r) ; object ?o is on rack ?r
		(in_drawer ?o ?d) ; object ?o is inside drawer ?d
		(in_pot ?o ?p) ; Object ?o is inside pot ?p, equivalent to 'inside' in the other domain.
		(in_bowl ?o ?b) ; Object ?o is in or inside bowl ?b.
		(on_plate ?o ?p) ; Object o is on plate p, representing cases for both snacks and general objects as in the two original .
		(in_cup ?o ?c) ; Object o is in cup c, where c can be a cup or a mug.
		(on_board ?o ?b) ; object o is on board b
		(on_chair_seat ?o ?c) ; object o is on the seat of chair c
		(on_couch ?o ?c) ; object o is on couch c
		(on_counter ?o ?c) ; object ?o is on counter ?c
		(on_floor ?o) ; object o is on the floor
		(on_stove ?o ?s) ; object ?o is on stove ?s
		(on_sink ?h ?s) ; holder h is on sink s
		(in_bin ?o ?b) ; object o is in bin b
		(in_box ?o ?b) ; object o is in box b
		(on_bed ?o ?b) ; object o is on bed b
		(in_pack ?s ?p) ; snack s is in pack p
		(in_holder ?o ?h) ; object o is in holder h
		(in_sink ?o ?s) ; object ?o is in sink ?s, identical to the original .
		(on_whiteboard_stand ?o ?s) ; object o is on whiteboard stand s
		(can_wipe_table ?o) ; object o can be used to wipe a table
		(can_wipe_bowl ?c) ; ?c can be used to wipe a bowl
		(can_stir_bowl ?o) ; object o can be used to stir a bowl
		(can_scoop_from_bowl ?s) ; scoop s can be used to scoop from a bowl
		(valid_stack_context ?o) ; Object ?o currently has a certified support chain to a stable root.
		(intrinsic_stack_target ?o) ; Object ?o has the physical affordance role intrinsic_stack_target.
		(stable_support_root ?o) ; Object ?o has the physical affordance role stable_support_root.
    )

	(:action pull_rod :parameters (?r ?o) :precondition (and (holding ?r ?o) (rod ?o) (not (is_pulled ?o))) :effect (and (is_pulled ?o)))

	(:action pour_box :parameters (?r ?s ?b) :precondition (and (holding ?r ?s) (scoop ?s) (scoop_contains ?s) (box ?b)) :effect (and (not (scoop_contains ?s)) (box_contains ?b)))

	(:action fix_tap :parameters (?r ?o) :precondition (and (holding ?r ?o) (tap ?o) (broken ?o)) :effect (and (fixed ?o) (not (broken ?o))))

	(:action pull_rope :parameters (?r ?o) :precondition (and (holding ?r ?o) (is_coiled ?o)) :effect (and (unfolded ?o) (not (is_coiled ?o))))

	(:action pull_from_bed :parameters (?r ?o ?b) :precondition (and (hand_free ?r) (on_bed ?o ?b) (bed ?b) (not (is_pulled ?o)) (clear ?o)) :effect (and (is_pulled ?o) (not (on_bed ?o ?b)) (not (valid_stack_context ?o))))

	(:action pick_from_pack :parameters (?r ?s ?p) :precondition (and (hand_free ?r) (pack ?p) (in_pack ?s ?p) (clear ?s)) :effect (and (holding ?r ?s) (not (hand_free ?r)) (not (in_pack ?s ?p)) (not (valid_stack_context ?s)) (not (clear ?s))))

	(:action grasp_from_bed :parameters (?r ?o ?b) :precondition (and (hand_free ?r) (on_bed ?o ?b) (bed ?b) (clear ?o)) :effect (and (holding ?r ?o) (not (on_bed ?o ?b)) (not (hand_free ?r)) (not (valid_stack_context ?o)) (not (clear ?o))))

	(:action drop_to_bed :parameters (?r ?o ?b) :precondition (and (holding ?r ?o) (bed ?b) (not (= ?o ?b))) :effect (and (hand_free ?r) (on_bed ?o ?b) (not (holding ?r ?o)) (when (or (stable_support_root ?b) (and (intrinsic_stack_target ?b) (valid_stack_context ?b))) (valid_stack_context ?o)) (not (clear ?b)) (clear ?o)))

	(:action pick_from_box :parameters (?r ?o ?b) :precondition (and (in_box ?o ?b) (hand_free ?r) (clear ?o)) :effect (and (holding ?r ?o) (not (in_box ?o ?b)) (not (hand_free ?r)) (not (valid_stack_context ?o)) (not (clear ?o))))

	(:action put_in_storage_box :parameters (?r ?o ?b) :precondition (and (holding ?r ?o) (storage_box ?b)) :effect (and (in_box ?o ?b) (hand_free ?r) (not (holding ?r ?o)) (clear ?o)))

	(:action pick_from_rack :parameters (?r ?o ?rk) :precondition (and (on_rack ?o ?rk) (hand_free ?r) (rack ?rk) (clear ?o)) :effect (and (not (on_rack ?o ?rk)) (not (hand_free ?r)) (holding ?r ?o) (not (valid_stack_context ?o)) (not (clear ?o))))

	(:action grasp_tap :parameters (?r ?o) :precondition (and (hand_free ?r) (tap ?o) (clear ?o)) :effect (and (holding ?r ?o) (not (hand_free ?r)) (not (valid_stack_context ?o)) (not (clear ?o))))

	(:action release_tap :parameters (?r ?o) :precondition (and (holding ?r ?o) (tap ?o)) :effect (and (hand_free ?r) (not (holding ?r ?o)) (clear ?o)))

	(:action place_on_whiteboard_stand :parameters (?r ?o ?s) :precondition (and (holding ?r ?o) (whiteboard_stand ?s) (not (= ?o ?s))) :effect (and (not (holding ?r ?o)) (on_whiteboard_stand ?o ?s) (hand_free ?r) (when (or (stable_support_root ?s) (and (intrinsic_stack_target ?s) (valid_stack_context ?s))) (valid_stack_context ?o)) (not (clear ?s)) (clear ?o)))

	(:action place_on_rack :parameters (?rob ?o ?r) :precondition (and (holding ?rob ?o) (rack ?r) (not (= ?o ?r))) :effect (and (on_rack ?o ?r) (hand_free ?rob) (not (holding ?rob ?o)) (when (or (stable_support_root ?r) (and (intrinsic_stack_target ?r) (valid_stack_context ?r))) (valid_stack_context ?o)) (not (clear ?r)) (clear ?o)))

	(:action place_in_sink :parameters (?r ?o ?s) :precondition (and (holding ?r ?o) (sink ?s)) :effect (and (in_sink ?o ?s) (hand_free ?r) (not (holding ?r ?o)) (clear ?o)))

	(:action pick_from_sink :parameters (?r ?o ?s) :precondition (and (in_sink ?o ?s) (sink ?s) (hand_free ?r) (clear ?o)) :effect (and (holding ?r ?o) (not (in_sink ?o ?s)) (not (hand_free ?r)) (not (valid_stack_context ?o)) (not (clear ?o))))

	(:action pick_from_holder_on_sink :parameters (?r ?o ?h ?s) :precondition (and (in_holder ?o ?h) (on_sink ?h ?s) (hand_free ?r) (holder ?h) (clear ?o)) :effect (and (holding ?r ?o) (not (in_holder ?o ?h)) (not (hand_free ?r)) (not (valid_stack_context ?o)) (not (clear ?o))))

	(:action put_in_holder_on_sink :parameters (?r ?o ?h ?s) :precondition (and (holding ?r ?o) (holder ?h) (sink ?s) (not (= ?h ?s))) :effect (and (in_holder ?o ?h) (on_sink ?h ?s) (hand_free ?r) (not (holding ?r ?o)) (when (or (stable_support_root ?s) (and (intrinsic_stack_target ?s) (valid_stack_context ?s))) (valid_stack_context ?h)) (not (clear ?s)) (clear ?o)))

	(:action fold_on_table :parameters (?r ?o ?t) :precondition (and (table ?t) (holding ?r ?o) (unfolded ?o) (not (= ?o ?t))) :effect (and (folded ?o) (on_table ?o ?t) (hand_free ?r) (not (holding ?r ?o)) (not (unfolded ?o)) (when (or (stable_support_root ?t) (and (intrinsic_stack_target ?t) (valid_stack_context ?t))) (valid_stack_context ?o)) (not (clear ?t)) (clear ?o)))

	(:action scoop_bowl :parameters (?r ?s ?b) :precondition (and (holding ?r ?s) (bowl ?b) (scoop ?s) (contains ?b) (can_scoop_from_bowl ?s)) :effect (and (scoop_contains ?s)))

	(:action stir_bowl :parameters (?r ?o ?b) :precondition (and (holding ?r ?o) (can_stir_bowl ?o) (bowl ?b)) :effect (and (stirred ?b)))

	(:action pour_into_bowl :parameters (?r ?from ?to ?t) :precondition (and (holding ?r ?from) (on_table ?to ?t) (table ?t) (bowl ?to) (not (emptied ?from))) :effect (and (poured ?from ?to) (emptied ?from)))

	(:action remove_lid :parameters (?r ?l ?p) :precondition (and (on ?l ?p) (lid ?l) (pot ?p) (hand_free ?r) (clear ?l) (not (= ?l ?p))) :effect (and (is_open ?p) (not (on ?l ?p)) (not (valid_stack_context ?l)) (clear ?p)))

	(:action pick_from_pot :parameters (?r ?o ?p) :precondition (and (in_pot ?o ?p) (is_open ?p) (hand_free ?r) (clear ?o)) :effect (and (holding ?r ?o) (not (in_pot ?o ?p)) (not (hand_free ?r)) (not (valid_stack_context ?o)) (not (clear ?o))))

	(:action press_remote :parameters (?r ?o) :precondition (and (hand_free ?r) (remote ?o)) :effect (and (pressed ?o) (not (hand_free ?r))))

	(:action grasp_bedspread :parameters (?r ?o) :precondition (and (hand_free ?r) (bedspread ?o) (clear ?o)) :effect (and (not (hand_free ?r)) (holding ?r ?o) (not (valid_stack_context ?o)) (not (clear ?o))))

	(:action straighten_bedspread :parameters (?r ?o) :precondition (and (holding ?r ?o) (bedspread ?o)) :effect (and (hand_free ?r) (is_straightened ?o) (not (holding ?r ?o)) (clear ?o)))

	(:action pick_from_floor :parameters (?r ?o) :precondition (and (hand_free ?r) (on_floor ?o) (clear ?o)) :effect (and (holding ?r ?o) (not (hand_free ?r)) (not (on_floor ?o)) (not (valid_stack_context ?o)) (not (clear ?o))))

	(:action pick_from_chair_seat :parameters (?r ?o ?c) :precondition (and (hand_free ?r) (chair ?c) (on_chair_seat ?o ?c) (clear ?o)) :effect (and (holding ?r ?o) (not (hand_free ?r)) (not (on_chair_seat ?o ?c)) (not (valid_stack_context ?o)) (not (clear ?o))))

	(:action place_on_chair_seat :parameters (?r ?o ?c) :precondition (and (holding ?r ?o) (chair ?c) (not (= ?o ?c))) :effect (and (on_chair_seat ?o ?c) (hand_free ?r) (not (holding ?r ?o)) (when (or (stable_support_root ?c) (and (intrinsic_stack_target ?c) (valid_stack_context ?c))) (valid_stack_context ?o)) (not (clear ?c)) (clear ?o)))

	(:action pick_from_counter :parameters (?r ?o ?c) :precondition (and (on_counter ?o ?c) (counter ?c) (hand_free ?r) (clear ?o)) :effect (and (not (on_counter ?o ?c)) (not (hand_free ?r)) (holding ?r ?o) (not (valid_stack_context ?o)) (not (clear ?o))))

	(:action put_on_counter :parameters (?r ?o ?c) :precondition (and (holding ?r ?o) (counter ?c) (not (= ?o ?c))) :effect (and (not (holding ?r ?o)) (hand_free ?r) (on_counter ?o ?c) (when (or (stable_support_root ?c) (and (intrinsic_stack_target ?c) (valid_stack_context ?c))) (valid_stack_context ?o)) (not (clear ?c)) (clear ?o)))

	(:action place_in_cup :parameters (?r ?o ?c) :precondition (and (holding ?r ?o) (cup ?c)) :effect (and (in_cup ?o ?c) (hand_free ?r) (not (holding ?r ?o)) (clear ?o)))

	(:action pick_from_couch :parameters (?r ?o ?c) :precondition (and (on_couch ?o ?c) (hand_free ?r) (couch ?c) (clear ?o)) :effect (and (not (on_couch ?o ?c)) (not (hand_free ?r)) (holding ?r ?o) (not (valid_stack_context ?o)) (not (clear ?o))))

	(:action pick_from_stove :parameters (?r ?o ?s) :precondition (and (stove ?s) (on_stove ?o ?s) (hand_free ?r) (clear ?o)) :effect (and (holding ?r ?o) (not (on_stove ?o ?s)) (not (hand_free ?r)) (not (valid_stack_context ?o)) (not (clear ?o))))

	(:action lean_on_wall :parameters (?r ?o ?w) :precondition (and (wall ?w) (holding ?r ?o)) :effect (and (leaning_on_wall ?o ?w) (hand_free ?r) (not (holding ?r ?o)) (clear ?o)))

	(:action put_in_bin :parameters (?r ?o ?b) :precondition (and (holding ?r ?o) (bin ?b)) :effect (and (in_bin ?o ?b) (hand_free ?r) (not (holding ?r ?o)) (clear ?o)))

	(:action place_on_board :parameters (?r ?o ?b) :precondition (and (holding ?r ?o) (board ?b) (not (= ?o ?b))) :effect (and (on_board ?o ?b) (hand_free ?r) (not (holding ?r ?o)) (when (or (stable_support_root ?b) (and (intrinsic_stack_target ?b) (valid_stack_context ?b))) (valid_stack_context ?o)) (not (clear ?b)) (clear ?o)))

	(:action pick_from_cup :parameters (?r ?o ?c) :precondition (and (cup ?c) (in_cup ?o ?c) (hand_free ?r) (clear ?o)) :effect (and (holding ?r ?o) (not (in_cup ?o ?c)) (not (hand_free ?r)) (not (valid_stack_context ?o)) (not (clear ?o))))

	(:action spread_on_couch :parameters (?r ?o ?c) :precondition (and (holding ?r ?o) (couch ?c) (not (= ?o ?c))) :effect (and (on_couch ?o ?c) (unfolded ?o) (hand_free ?r) (not (holding ?r ?o)) (when (or (stable_support_root ?c) (and (intrinsic_stack_target ?c) (valid_stack_context ?c))) (valid_stack_context ?o)) (not (clear ?c)) (clear ?o)))

	(:action wipe_table :parameters (?r ?o ?t) :precondition (and (holding ?r ?o) (can_wipe_table ?o) (table ?t) (not (wiped ?t))) :effect (wiped ?t))

	(:action push_from_table :parameters (?r ?o ?t) :precondition (and (on_table ?o ?t) (table ?t) (hand_free ?r)) :effect (and (pushed ?o)))

	(:action slide_from_table :parameters (?r ?o ?t) :precondition (and (on_table ?o ?t) (table ?t) (hand_free ?r)) :effect (and (slid ?o)))

	(:action scrunch_on_table :parameters (?r ?o ?t) :precondition (and (holding ?r ?o) (table ?t) (not (= ?o ?t))) :effect (and (on_table ?o ?t) (scrunched ?o) (hand_free ?r) (not (holding ?r ?o)) (when (or (stable_support_root ?t) (and (intrinsic_stack_target ?t) (valid_stack_context ?t))) (valid_stack_context ?o)) (not (clear ?t)) (clear ?o)))

	(:action put_on_plate :parameters (?r ?o ?p ?t) :precondition (and (holding ?r ?o) (plate ?p) (on_table ?p ?t) (table ?t) (not (= ?o ?p)) (clear ?p)) :effect (and (on_plate ?o ?p) (hand_free ?r) (not (holding ?r ?o)) (when (or (stable_support_root ?p) (and (intrinsic_stack_target ?p) (valid_stack_context ?p))) (valid_stack_context ?o)) (not (clear ?p)) (clear ?o)))

	(:action unstack :parameters (?r ?o1 ?o2) :precondition (and (on ?o1 ?o2) (clear ?o1) (hand_free ?r) (not (= ?o1 ?o2))) :effect (and (holding ?r ?o1) (not (on ?o1 ?o2)) (not (hand_free ?r)) (clear ?o2) (not (clear ?o1)) (not (valid_stack_context ?o1))))

	(:action stack :parameters (?r ?o1 ?o2) :precondition (and (holding ?r ?o1) (clear ?o2) (intrinsic_stack_target ?o2) (valid_stack_context ?o2) (not (= ?o1 ?o2))) :effect (and (on ?o1 ?o2) (hand_free ?r) (clear ?o1) (not (holding ?r ?o1)) (not (clear ?o2)) (when (or (stable_support_root ?o2) (and (intrinsic_stack_target ?o2) (valid_stack_context ?o2))) (valid_stack_context ?o1))))

	(:action place_on_table :parameters (?r ?o ?t) :precondition (and (holding ?r ?o) (table ?t) (not (= ?o ?t))) :effect (and (on_table ?o ?t) (hand_free ?r) (clear ?o) (not (holding ?r ?o)) (when (or (stable_support_root ?t) (and (intrinsic_stack_target ?t) (valid_stack_context ?t))) (valid_stack_context ?o)) (not (clear ?t))))

	(:action pick_from_table :parameters (?r ?o ?t) :precondition (and (hand_free ?r) (table ?t) (on_table ?o ?t) (clear ?o)) :effect (and (holding ?r ?o) (not (on_table ?o ?t)) (not (hand_free ?r)) (not (clear ?o)) (not (valid_stack_context ?o))))

	(:action pick_from_bowl :parameters (?r ?o ?b) :precondition (and (hand_free ?r) (in_bowl ?o ?b) (bowl ?b) (clear ?o)) :effect (and (holding ?r ?o) (not (hand_free ?r)) (not (in_bowl ?o ?b)) (not (valid_stack_context ?o)) (not (clear ?o))))

	(:action put_in_bowl :parameters (?r ?o ?b ?t) :precondition (and (holding ?r ?o) (bowl ?b) (on_table ?b ?t) (table ?t)) :effect (and (in_bowl ?o ?b) (hand_free ?r) (not (holding ?r ?o)) (clear ?o)))

	(:action wipe_bowl :parameters (?r ?o ?b) :precondition (and (holding ?r ?o) (can_wipe_bowl ?o) (bowl ?b) (not (wiped ?b))) :effect (wiped ?b))

	(:action tilt_over_open_object :parameters (?r ?o ?x) :precondition (and (holding ?r ?o) (is_open ?x)) :effect (and (emptied ?o)))

	(:action press_spacebar :parameters (?r ?x) :precondition (and (hand_free ?r) (is_open ?x)) :effect (and (spacebar_pressed ?x)))

	(:action open_trash_chute :parameters (?r ?x) :precondition (and (trash_chute ?x) (not (is_open ?x)) (hand_free ?r)) :effect (and (is_open ?x)))

	(:action close_drawer :parameters (?r ?x) :precondition (and (hand_free ?r) (is_open ?x) (drawer ?x)) :effect (and (not (is_open ?x))))

	(:action open_drawer :parameters (?r ?x) :precondition (and (hand_free ?r) (drawer ?x) (not (is_open ?x))) :effect (and (is_open ?x)))

	(:action pick_from_drawer :parameters (?r ?o ?d) :precondition (and (hand_free ?r) (in_drawer ?o ?d) (is_open ?d) (drawer ?d) (clear ?o)) :effect (and (not (in_drawer ?o ?d)) (not (hand_free ?r)) (holding ?r ?o) (not (valid_stack_context ?o)) (not (clear ?o))))

	(:action place_in_drawer :parameters (?r ?o ?x) :precondition (and (holding ?r ?o) (is_open ?x) (drawer ?x)) :effect (and (in_drawer ?o ?x) (hand_free ?r) (not (holding ?r ?o)) (clear ?o)))

	(:action place_in_pot :parameters (?r ?o ?p) :precondition (and (holding ?r ?o) (pot ?p) (is_open ?p)) :effect (and (in_pot ?o ?p) (hand_free ?r) (not (holding ?r ?o)) (clear ?o)))
)
